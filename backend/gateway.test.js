const test = require("node:test");
const assert = require("node:assert");
const app = require("./index");

let server, base;
test.before(() => new Promise((ok) => { server = app.listen(0, () => { base = `http://127.0.0.1:${server.address().port}`; ok(); }); }));
test.after(() => server.close());

const post = (body) => fetch(`${base}/api/predict`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

test("rejects out-of-range input", async () => {
  const r = await post({ study_hours: 99, sleep_hours: 6, breaks: 2, stress_level: 5, exercise_hours: 1, deadlines_week: 2 });
  assert.equal(r.status, 400);
});
test("rejects shell-injection style input", async () => {
  const r = await post({ study_hours: "6; rm -rf /", sleep_hours: 6, breaks: 2, stress_level: 5, exercise_hours: 1, deadlines_week: 2 });
  assert.equal(r.status, 400);
});
test("rejects missing fields", async () => {
  assert.equal((await post({})).status, 400);
});
