const base = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";
let runtime;
const loaded = new Set();

async function getRuntime() {
  if (!runtime) {
    importScripts(base + "pyodide.js");
    runtime = await loadPyodide({ indexURL: base });
  }
  return runtime;
}

self.onmessage = async ({ data: { code, tests, engine } }) => {
  const output = [];
  let namespace;
  try {
    const py = await getRuntime();
    if (engine === "numpy" && !loaded.has("numpy")) {
      await py.loadPackage("numpy");
      loaded.add("numpy");
    }
    const capture = (line) => {
      if (output.length < 100) output.push(line.slice(0, 2000));
    };
    py.setStdout({ batched: capture });
    py.setStderr({ batched: capture });
    namespace = py.runPython("dict(__name__='__main__')");
    namespace.set("student_source", code);
    await py.runPythonAsync(code, { globals: namespace, filename: "cozum.py" });
    if (tests) await py.runPythonAsync(tests, { globals: namespace, filename: "kontroller.py" });
    self.postMessage({ ok: true, output: output.join("\n") });
  } catch (error) {
    self.postMessage({ ok: false, output: [...output, String(error)].join("\n") });
  } finally {
    namespace?.destroy();
  }
};
