// The page's tracker (robotnav/tracker.js), run under Node on looks written by Python, so tests/test_tracking.py can
// hold it to robotnav.tracking decision for decision and number for number.
//   node tools/track_check.js cases.json > results.json
// cases.json: { cases: [{ settings, every, looks: [[n, t, tx, tz, [[mx, mz, r00, r01, r11], ...]], ...] }] }
// For each case: the track each detection went to, the confirmed tracks after every look by tower `every` and the
// ids confirmed, in order.
"use strict";
const fs = require("fs"), path = require("path");
const TRACKER = require(path.join(__dirname, "..", "robotnav", "tracker.js"));
const cases = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const out = cases.cases.map(c => {
  const trk = TRACKER.make(c.settings), got = [], held = [];
  for (const [n, t, tx, tz, meas] of c.looks) {
    got.push(trk.look(n, t, meas, tx, tz));
    if (n === c.every) held.push(trk.confirmed(t));
  }
  return { got, held, confirmed: trk.confirmedIds, next: trk.nextId };
});
process.stdout.write(JSON.stringify(out));
