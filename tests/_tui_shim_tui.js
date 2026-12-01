// Stub for `@opencode/plugin/tui`, aliased in by esbuild for the popup layout test.
// `Plugin.define` in the real harness registers the plugin; here it just returns the config
// object so the driver can call `setup(context)` against a fake context and read what rendered.
export const Plugin = {
  define: (cfg) => cfg,
};
