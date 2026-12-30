// deno run --unstable-webgpu --allow-read --allow-write=TMP run_page.js certify.html TMP MODE CORRUPT NAME...
// Runs the script of certify.html on this GPU with just enough of a DOM, and prints the report it exports.
// Only the functions named are checked; the certificate of CORRUPT is falsified first ("-" for none).
const [page, tmp, mode, corrupt, ...names] = Deno.args;
const html = await Deno.readTextFile(page);
const script = html.match(/<script type="module">([\s\S]*?)<\/script>/)[1];
const data = JSON.parse(html.match(/<script id="data"[^>]*>([\s\S]*?)<\/script>/)[1]);
data.functions = Object.fromEntries(names.map((n) => [n, data.functions[n]]));
if (corrupt !== "-") data.functions[corrupt].chunks = data.functions[corrupt].chunks.map(() => "0".repeat(16));

class Element {
  className = ""; value = ""; hidden = false; disabled = false; children = []; #text = "";
  get textContent() { return this.#text; }
  set textContent(text) { this.#text = String(text); this.children = []; }
  insertRow() { return this.appendChild(new Element()); }
  insertCell() { return this.appendChild(new Element()); }
  appendChild(child) { this.children.push(child); return child; }
  querySelector() { return this.children[0] ?? this.appendChild(new Element()); }
  get text() { return [this.#text, ...this.children.map((c) => c.text)].filter(Boolean).join(" | "); }
}
const elements = {};
globalThis.document = {
  getElementById: (id) => elements[id] ??= new Element(),
  createElement: () => new Element(),
};
globalThis.window = globalThis;
globalThis.isSecureContext = true;
document.getElementById("data").textContent = JSON.stringify(data);
document.getElementById("mode").value = mode;
await Deno.writeTextFile(`${tmp}/page.js`, script);
await import(`file://${tmp}/page.js`);
if (!await navigator.gpu?.requestAdapter()) Deno.exit(77);
await elements.go.onclick();
const rows = Object.fromEntries(elements.rows.children.map((row, i) =>
  [names[i], row.children.slice(1).map((cell) => ({ className: cell.className, text: cell.text }))]));
console.log(JSON.stringify({ report: window.report, status: elements.status.textContent, rows }));
Deno.exit(0);
