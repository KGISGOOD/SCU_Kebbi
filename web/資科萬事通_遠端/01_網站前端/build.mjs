// A normal build uses the dependencies from this directory's package.json.
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
const root = fileURLToPath(new URL('.', import.meta.url));
const packages = process.env.SCU_BUILD_DEPS || path.join(root, 'node_modules');
const esbuild = createRequire(path.join(packages, 'build.cjs'))('esbuild');
await esbuild.build({
  entryPoints: ['src/main.tsx'], absWorkingDir: root, bundle: true, minify: true,
  format: 'esm', target: 'es2022', charset: 'utf8', legalComments: 'eof',
  nodePaths: [packages], alias: {
    '@': root,
    'three/addons': path.join(packages, 'three/examples/jsm'),
    'three': path.join(packages, 'three/build/three.module.js'),
    'react': path.join(packages, 'react'),
    'react-dom': path.join(packages, 'react-dom'),
  },
  define: { 'process.env.NODE_ENV': '"production"' },
  outfile: 'web/app.js', logLevel: 'info',
});
