// End-to-end browser check for the food demo site.
// Serves food_demo/web, uploads a fixture photo, compares the browser's top-3 with the Python
// reference, then repeats the check with the network switched off (service worker / offline).
//
// Run:  node food_demo/tests/browser_check.js     (uses the Playwright install on this machine)
const { chromium } = require("playwright");
const { spawn } = require("child_process");
const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..", "..");
const WEB = path.join(ROOT, "food_demo", "web");
const FIX = path.join(__dirname, "fixtures");
const PORT = process.env.PORT || "8765";
const BASE = `http://localhost:${PORT}`;
const expected = JSON.parse(fs.readFileSync(path.join(FIX, "expected.json"), "utf8"));

function fail(msg) {
  console.error("FAIL:", msg);
  process.exitCode = 1;
}
function ok(msg) {
  console.log("ok:", msg);
}

async function readResults(page) {
  return page.$$eval("#results li", (lis) =>
    lis.map((li) => ({
      label: li.querySelector(".name").textContent,
      pct: li.querySelector(".pct").textContent,
    })));
}

(async () => {
  const server = spawn("python3", ["-m", "http.server", PORT, "--bind", "127.0.0.1", "--directory", WEB],
    { stdio: "ignore" });
  await new Promise((r) => setTimeout(r, 800));

  const browser = await chromium.launch();
  const context = await browser.newContext();
  const page = await context.newPage();
  const external = [];
  const errors = [];
  page.on("request", (req) => {
    const u = new URL(req.url());
    if (u.origin !== BASE) external.push(req.url());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });

  try {
    await page.goto(BASE + "/index.html");
    await page.waitForFunction(() => document.getElementById("status").textContent.length > 0, null, { timeout: 15000 });
    const banner = await page.isVisible("#demo-banner");
    banner ? ok("demo banner shown for demo model") : fail("demo banner not shown");

    // Online: upload and compare predictions with Python.
    await page.setInputFiles("#picker", path.join(FIX, "test_32.png"));
    await page.waitForSelector("#results li", { timeout: 60000 });
    let got = await readResults(page);
    const want = expected.top.map((t) => t.label);
    if (JSON.stringify(got.map((g) => g.label)) === JSON.stringify(want)) {
      ok(`top-3 labels match Python: ${want.join(", ")}`);
    } else {
      fail(`top-3 mismatch. browser=${JSON.stringify(got)} python=${JSON.stringify(want)}`);
    }
    const timing = await page.textContent("#timing");
    /ms\./.test(timing) ? ok(`timing shown: ${timing}`) : fail("timing not shown");

    // Make sure the service worker takes control, then reload so the page is served by it.
    await page.evaluate(() => navigator.serviceWorker.ready);
    await page.reload();
    await page.waitForFunction(() => navigator.serviceWorker.controller !== null, null, { timeout: 15000 });
    await page.waitForFunction(() => document.getElementById("status").textContent.length > 0, null, { timeout: 15000 });
    // Warm the model cache through the service worker (first inference after reload).
    await page.setInputFiles("#picker", path.join(FIX, "test_32.png"));
    await page.waitForSelector("#results li", { timeout: 60000 });

    // Offline: no network at all. The page must still load and classify.
    await context.setOffline(true);
    await page.reload();
    await page.waitForFunction(() => document.getElementById("status").textContent.length > 0, null, { timeout: 15000 });
    await page.setInputFiles("#picker", path.join(FIX, "test_32.png"));
    await page.waitForFunction(() => document.querySelectorAll("#results li").length === 3, null, { timeout: 60000 });
    got = await readResults(page);
    JSON.stringify(got.map((g) => g.label)) === JSON.stringify(want)
      ? ok("offline: page loads and gives the same top-3")
      : fail(`offline result differs: ${JSON.stringify(got)}`);
    const badge = await page.textContent("#netbadge");
    /Offline/.test(badge) ? ok(`offline badge: "${badge}"`) : fail(`offline badge not shown: "${badge}"`);
    await context.setOffline(false);

    // Benchmark page renders the table.
    await page.goto(BASE + "/benchmark.html");
    await page.waitForSelector("#table tbody tr", { timeout: 15000 });
    const rows = await page.$$eval("#table tbody tr", (trs) => trs.length);
    rows === 4 ? ok(`benchmark page renders ${rows} variants`) : fail(`benchmark rows=${rows}`);

    external.length === 0 ? ok("no requests left the site (no CDN, no analytics)")
      : fail("external requests: " + external.join(", "));
    errors.length === 0 ? ok("no console or page errors")
      : fail("console/page errors: " + errors.join(" | "));
  } catch (e) {
    fail(String(e && e.stack ? e.stack : e));
    await page.screenshot({ path: path.join(FIX, "failure.png") }).catch(() => {});
  } finally {
    await browser.close();
    server.kill();
  }
  console.log(process.exitCode ? "BROWSER CHECK FAILED" : "BROWSER CHECK PASSED");
})();
