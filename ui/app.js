/* ZERO workbench client. No innerHTML: every value reaches the DOM as text. */
(function () {
  "use strict";

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
  function id(s) { return document.getElementById(s); }
  function fmt(x, d) {
    if (x === null || x === undefined || (typeof x === "number" && !isFinite(x))) return "—";
    return typeof x === "number" ? x.toFixed(d === undefined ? 3 : d) : String(x);
  }

  var root = document.documentElement;
  function setTheme(t) {
    root.setAttribute("data-theme", t);
    try { localStorage.setItem("zero-theme", t); } catch (e) { /* storage blocked */ }
    id("theme").setAttribute("aria-label", t === "dark" ? "Switch to light theme" : "Switch to dark theme");
  }
  setTheme(root.getAttribute("data-theme") === "dark" ? "dark" : "light");
  id("theme").addEventListener("click", function () {
    setTheme(root.getAttribute("data-theme") === "dark" ? "light" : "dark");
  });

  function status(text) { id("status").textContent = text; }
  function output(lines) {
    var pre = id("output");
    clear(pre);
    lines.forEach(function (line, i) {
      pre.appendChild(el("span", i === 0 ? "a" : "", line));
      if (i < lines.length - 1) pre.appendChild(document.createTextNode("\n"));
    });
  }
  function post(path, body) {
    status("requesting");
    return fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    }).then(function (r) { return r.json().then(function (j) { return { ok: r.ok, data: j }; }); });
  }

  /* ---- 01: measured figures from README.md ---- */
  fetch("/api/overview").then(function (r) { return r.json(); }).then(function (d) {
    var body = id("reference-rows");
    clear(body);
    d.reference.forEach(function (row) {
      var tr = document.createElement("tr");
      tr.appendChild(el("td", "", row.task));
      var values = row.accuracy !== undefined
        ? ["accuracy " + fmt(row.accuracy), "F1 " + fmt(row.f1)]
        : ["ARI " + fmt(row.ari), "NMI " + fmt(row.nmi)];
      tr.appendChild(el("td", "blue", values.join(" · ")));
      body.appendChild(tr);
    });
  }).catch(function (e) { status("overview unavailable: " + e.message); });

  /* ---- 02: real pipeline, guard and cleaner ---- */
  function fillTables(d) {
    id("s-docs").textContent = d.corpus;
    id("s-feats").textContent = d.features;
    id("s-ari").textContent = fmt(d.ari);
    id("s-nmi").textContent = fmt(d.nmi);

    [["cluster-rows", d.clusters], ["topic-rows", d.topics]].forEach(function (pair) {
      var body = id(pair[0]);
      clear(body);
      pair[1].forEach(function (item) {
        var tr = document.createElement("tr");
        tr.appendChild(el("td", "mono", item.id));
        tr.appendChild(el("td", "", item.label));
        tr.appendChild(el("td", "mono-sm", item.terms.join(" ")));
        body.appendChild(tr);
      });
    });
  }

  function runPipeline() {
    id("run-pipeline").disabled = true;
    id("launch").disabled = true;
    status("computing");
    output(["clean_corpus(6 docs) → TF-IDF → KMeans → LDA  [SAMPLE]"]);
    post("/api/run", {}).then(function (res) {
      if (!res.ok) { output(["Error: " + (res.data.error || "request failed")]); status("error"); return; }
      var d = res.data;
      fillTables(d);
      var lines = [
        "corpus " + d.corpus + " docs · " + d.features + " tf-idf terms",
        "ARI " + fmt(d.ari) + "   NMI " + fmt(d.nmi),
        ""
      ];
      d.clusters.forEach(function (c) { lines.push("cluster " + c.id + "  " + c.label + "  [" + c.terms.join(", ") + "]"); });
      lines.push("");
      d.topics.forEach(function (t) { lines.push("topic   " + t.id + "  " + t.label + "  [" + t.terms.join(", ") + "]"); });
      output(lines);
      status("ok · real src modules");
    }).catch(function (e) { output(["Request failed: " + e.message]); status("error"); })
      .finally(function () {
        id("run-pipeline").disabled = false;
        id("launch").disabled = false;
      });
  }
  id("run-pipeline").addEventListener("click", runPipeline);
  id("launch").addEventListener("click", function () {
    id("workbench").scrollIntoView({ behavior: "smooth" });
    runPipeline();
  });

  id("run-guard").addEventListener("click", function () {
    var k = Number(id("k-value").value);
    if (!isFinite(k) || Math.floor(k) !== k) {
      output(["k must be an integer."]); status("invalid input"); return;
    }
    post("/api/guard", { k: k }).then(function (res) {
      if (!res.ok) { output(["Error: " + (res.data.error || "request failed")]); status("error"); return; }
      var d = res.data;
      output([
        "kmeans.cluster(matrix, k=" + d.k + ") with 6 SAMPLE documents",
        d.raised ? "raised ValueError: " + d.error : "accepted (k <= document count)"
      ]);
      status(d.raised ? "ok · no clamp" : "ok");
    }).catch(function (e) { output(["Request failed: " + e.message]); status("error"); });
  });

  id("run-clean").addEventListener("click", function () {
    post("/api/clean", { text: id("one-doc").value }).then(function (res) {
      if (!res.ok) { output(["Error: " + (res.data.error || "request failed")]); status("error"); return; }
      output(["clean(text):", res.data.cleaned]);
      status("ok · textContent rendered");
    }).catch(function (e) { output(["Request failed: " + e.message]); status("error"); });
  });
})();
