// Renders benchmark.json (written by scripts/fetch_assets.py or scripts/make_demo_assets.py).
(async function () {
  const el = (tag, props = {}, children = []) => {
    const n = document.createElement(tag);
    Object.assign(n, props);
    for (const c of children) n.append(c);
    return n;
  };

  const data = await (await fetch("benchmark.json", { cache: "no-cache" })).json();
  if (data.demo) document.getElementById("demo-banner").hidden = false;
  document.getElementById("intro").textContent =
    "Dataset: " + data.dataset + ". Latency is one inference on one CPU thread.";

  const rows = data.variants;
  const fmt = (x, d = 1) => (x == null ? "n/a" : Number(x).toFixed(d));

  const table = el("table", {}, [
    el("thead", {}, [el("tr", {}, ["Variant", "Size (MB)", "Top-1", "Median ms", "P90 ms"]
      .map((t) => el("th", { textContent: t })))]),
    el("tbody", {}, rows.map((r) => el("tr", {}, [
      el("td", { textContent: r.name }),
      el("td", { textContent: fmt(r.size_mb, 1) }),
      el("td", { textContent: fmt(r.top1, 3) }),
      el("td", { textContent: fmt(r.latency_median_ms, 2) }),
      el("td", { textContent: fmt(r.latency_p90_ms, 2) }),
    ]))),
  ]);
  document.getElementById("table").append(table);

  function bars(container, valueOf, format, max) {
    container.innerHTML = "";
    for (const r of rows) {
      const v = valueOf(r);
      const pct = max ? Math.min(100, (v / max) * 100) : 100;
      container.append(el("div", { className: "bar-row" }, [
        el("span", { textContent: r.name }),
        el("div", { className: "track" }, [el("div", { style: `width:${pct}%` })]),
        el("span", { className: "val", textContent: format(v) }),
      ]));
    }
  }
  const maxSize = Math.max(...rows.map((r) => r.size_mb));
  bars(document.getElementById("bars-size"), (r) => r.size_mb, (v) => fmt(v, 1) + " MB", maxSize);
  bars(document.getElementById("bars-acc"), (r) => r.top1, (v) => fmt(v, 3), 1);

  document.getElementById("footnote").textContent =
    "Latency was measured on the host CPU for the table above. Phone and browser numbers are " +
    "reported separately once they are measured on the device.";
})();
