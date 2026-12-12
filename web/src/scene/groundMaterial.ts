import { DataTexture, LinearFilter, LinearMipmapLinearFilter, MeshStandardMaterial, RepeatWrapping, RGBAFormat } from "three";
import { noiseField } from "../core/groundDetail";

// The ground's shader: three's MeshStandardMaterial (vertex colours, PBR lighting, shadows, fog), extended with the
// classic page's procedural detail (robotnav/viewer3d.html: GROUND_GLSL). No image files: a 256² noise texture made
// in code drives grass that runs lusher or drier, sand with wind ripples, rock with lumps and strata on cliffs, wet
// ground at the water's edge, and baked ambient occlusion. Detail kinds come per vertex (aMat: grass, sand, rock,
// wet), the ripples' direction too (aWind), and the AO (aAO); see core/groundDetail.ts.
//
// The search, sensor, threat and camera overlays of the classic page live in this same shader there; they arrive
// with the screens that use them (README, stage 2).

let noise: DataTexture | null = null;
/** The shared noise texture: two independent tiling fields in R and G. */
export function noiseTexture(): DataTexture {
  if (noise) return noise;
  const N = 256;
  noise = new DataTexture(noiseField(N), N, N, RGBAFormat);
  noise.wrapS = noise.wrapT = RepeatWrapping;
  noise.magFilter = LinearFilter;
  noise.minFilter = LinearMipmapLinearFilter;
  noise.generateMipmaps = true;
  noise.needsUpdate = true;
  return noise;
}

const GROUND_VERT_PARS = /* glsl */ `
attribute vec4 aMat;
attribute vec2 aWind;
attribute float aAO;
varying vec4 vMat;
varying vec2 vWind;
varying vec3 vWPos;
varying float vAO;`;

const GROUND_FRAG_PARS = /* glsl */ `
uniform sampler2D uNoise;
uniform float uCine;                                 // 1 in the cinematic look
uniform float uRipple;                               // how strong the sand's ripples are on this map
varying vec4 vMat;                                   // grass, sand, rock; wet
varying vec2 vWind;                                  // sand ripples run across this direction
varying vec3 vWPos;
varying float vAO;                                   // how much of the sky the ground here sees (baked)
float gN1, gN2, gN3;                                 // noise at three scales, shared by the colour and the normal
vec3 groundTint(vec2 p) {
  gN1 = texture2D(uNoise, p * 0.043).r; gN2 = texture2D(uNoise, p * 0.19 + 0.31).g; gN3 = texture2D(uNoise, p * 0.9 + 0.7).r;
  float n4 = texture2D(uNoise, p * 3.1 + 0.2).g, macro = texture2D(uNoise, p * 0.0115 + 0.53).g;
  vec3 grass = vec3(mix(0.8, 1.14, gN1) * mix(0.86, 1.1, gN2) * mix(0.94, 1.05, n4));
  grass *= vec3(mix(0.94, 1.08, gN2), 1.0, mix(1.04, 0.92, gN2));         // some patches drift toward straw
  grass *= mix(vec3(0.9, 0.95, 0.88), vec3(1.07, 1.04, 0.97), macro);     // and whole hillsides run lusher or drier
  vec3 sand = vec3(mix(0.93, 1.06, gN1) * mix(0.95, 1.05, gN3) * mix(0.97, 1.03, n4) * mix(0.94, 1.05, macro));
  vec3 rock = vec3(mix(0.7, 1.2, gN3) * mix(0.84, 1.12, gN2) * mix(0.88, 1.12, n4));
  float steep = 1.0 - smoothstep(0.72, 0.9, dot(viewMatrix[1].xyz, normalize(vNormal)));   // cliffs and steep banks
  float band = sin(vWPos.y * 3.4 + gN2 * 6.0 + gN1 * 2.5);                                   // strata, bent by the noise
  rock *= 1.0 + steep * (0.09 * band - 0.16 * smoothstep(0.82, 0.99, -band));               // layers with dark seams
  rock *= mix(vec3(1.0), mix(vec3(1.04, 1.0, 0.95), vec3(0.95, 0.99, 1.04), smoothstep(-0.8, 0.8, sin(vWPos.y * 0.9 + gN1 * 3.0))), steep);
  float sum = vMat.x + vMat.y + vMat.z + 1e-4;
  rock = mix(rock, vec3(1.0), 0.5 * vMat.y / sum);   // a steep sand bank: sand, not scree
  vec3 t = (grass * vMat.x + sand * vMat.y + rock * vMat.z) / sum;
  return t * (1.0 - 0.14 * vMat.w);                  // wet ground is darker
}
vec3 groundNormal(vec3 nv, vec2 p) {
  vec3 n = vec3(dot(viewMatrix[0].xyz, nv), dot(viewMatrix[1].xyz, nv), dot(viewMatrix[2].xyz, nv));   // to the world
  float sum = vMat.x + vMat.y + vMat.z + 1e-4, near = 1.0 - smoothstep(25.0, 70.0, length(vViewPosition));
  vec2 s = vec2(0.0);
  float sandK = vMat.y / sum;
  if (sandK > 0.01) {                                // ripples: crests across the wind, bent by the noise
    vec2 dir = normalize(vWind + vec2(1e-5, 0.0));
    float ph = dot(p, dir) * 17.0 + gN1 * 18.0 + gN2 * 5.0;
    float amp = sandK * (1.0 - smoothstep(0.8, 2.2, fwidth(ph))) * smoothstep(0.86, 0.97, n.y) * mix(0.25, 1.0, gN2) * (1.0 - 0.35 * uCine) * uRipple;
    s += dir * ((sin(ph) + 0.3 * sin(2.0 * ph)) * 0.24 * amp);   // gentle on the windward side, steeper in the lee
  }
  float lumpK = (vMat.x * 0.06 + vMat.z * 0.7 * (1.0 - 0.6 * sandK)) / sum * near * (1.0 - 0.3 * uCine);
  if (lumpK > 0.002) {                               // lumps on grass and rock: the gradient of the fine noise
    float e = 0.12;
    s += vec2(texture2D(uNoise, (p + vec2(e, 0.0)) * 0.9 + 0.7).r - gN3, texture2D(uNoise, (p + vec2(0.0, e)) * 0.9 + 0.7).r - gN3) / e * lumpK;
  }
  n = normalize(n - vec3(s.x, 0.0, s.y));
  return normalize((viewMatrix * vec4(n, 0.0)).xyz);
}`;

/** Replace a shader chunk, and say so if three ever renames it (the classic page's guard, for future upgrades). */
function put(src: string, at: string, code: string): string {
  if (!src.includes(at)) console.warn(`ground shader: "${at}" not found`);
  return src.replace(at, code);
}

export interface GroundUniforms {
  uNoise: { value: DataTexture };
  uCine: { value: number };
  uRipple: { value: number };
}

/** A ground material and its uniforms (set uCine and uRipple when the look or the map changes; no recompile). */
export function makeGroundMaterial(): { material: MeshStandardMaterial; uniforms: GroundUniforms } {
  const uniforms: GroundUniforms = { uNoise: { value: noiseTexture() }, uCine: { value: 0 }, uRipple: { value: 1 } };
  const material = new MeshStandardMaterial({ vertexColors: true, roughness: 0.95, metalness: 0 });
  material.onBeforeCompile = sh => {
    Object.assign(sh.uniforms, uniforms);
    let v = sh.vertexShader, f = sh.fragmentShader;
    v = put(v, "#include <common>", "#include <common>\n" + GROUND_VERT_PARS);
    v = put(v, "#include <begin_vertex>",
      "#include <begin_vertex>\n  vMat = aMat; vWind = aWind; vAO = aAO; vWPos = (modelMatrix * vec4(transformed, 1.0)).xyz;");
    // after the last pars chunk, so vNormal and vViewPosition are declared
    f = put(f, "#include <clipping_planes_pars_fragment>", "#include <clipping_planes_pars_fragment>\n" + GROUND_FRAG_PARS);
    f = put(f, "#include <color_fragment>", "#include <color_fragment>\n  diffuseColor.rgb *= groundTint(vWPos.xz);");
    f = put(f, "#include <roughnessmap_fragment>", "#include <roughnessmap_fragment>\n  roughnessFactor = mix(roughnessFactor, 0.4, vMat.w * 0.85);");
    f = put(f, "#include <normal_fragment_maps>", "#include <normal_fragment_maps>\n  normal = groundNormal(normal, vWPos.xz);");
    f = put(f, "#include <aomap_fragment>",
      "#include <aomap_fragment>\n  reflectedLight.indirectDiffuse *= vAO; reflectedLight.directDiffuse *= mix(1.0, vAO, 0.15);");
    sh.vertexShader = v; sh.fragmentShader = f;
  };
  material.customProgramCacheKey = () => "brubus-ground";
  return { material, uniforms };
}
