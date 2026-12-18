// Run inside demo/. Pipe the JPEG stream to FFmpeg as documented in README.md.
import { chromium } from 'playwright';
import { once } from 'node:events';
import { resolve } from 'node:path';
const browser = await chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
try {
  const page = await browser.newPage();
  const imports = {three: '/node_modules/three/build/three.module.js'};
  const files = new Map([
    ['/studio.js', 'scripts/studio.js'],
    ['/rollouts.json', 'src/lib/rollouts.json'],
    ...[imports.three, '/node_modules/three/build/three.core.js', '/node_modules/three/examples/jsm/utils/BufferGeometryUtils.js', '/node_modules/three/examples/jsm/geometries/RoundedBoxGeometry.js']
      .map(path => [path, path.slice(1)])
  ]);
  await page.route('**/*', route => {
    const path = new URL(route.request().url()).pathname;
    if (path === '/') return route.fulfill({contentType: 'text/html', body:
      '<script type="importmap">' + JSON.stringify({imports}) + '</script><script type="module" src="/studio.js"></script>'});
    if (!files.has(path)) { console.error('Missing:', path); return route.abort(); }
    return route.fulfill({path: resolve(files.get(path))});
  });
  page.on('pageerror', error => console.error(error));
  await page.goto('http://localhost/');
  await page.waitForFunction(() => typeof window.draw === 'function');
  for (let run = 0; run < 5; run++) {
    for (let i = -200; i < 300; i += 2) {
      const frame = await page.evaluate(([r,k]) => window.draw(r,k), [run,i]);
      if (!process.stdout.write(Buffer.from(frame, 'base64'))) await once(process.stdout, 'drain');
      if (process.argv.includes('--snapshot')) break;
    }
    if (process.argv.includes('--snapshot')) break;
  }
} finally {
  await browser.close();
}
