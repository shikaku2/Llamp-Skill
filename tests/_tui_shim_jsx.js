// JSX factory for the bundled plugin: the TUI's <box>/<text> trees become plain objects a test
// can walk, so the popup's LAYOUT is asserted rather than remembered from a terminal.
// Injected by esbuild (`--inject`), which is what makes the bare `__jsx` identifier resolve.
globalThis.__jsx = (tag, attrs, ...children) => ({ tag, attrs, children });
