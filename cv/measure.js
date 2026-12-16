const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const mmpx = 96/25.4;
  const W = Math.round(182*mmpx);  // A4 210mm - 14mm*2 margins
  const p = await b.newPage({ viewport: { width: W, height: Math.round(273*mmpx) } });
  await p.emulateMedia({ media: 'print' });
  await p.goto('file:///home/user/joanne-portfolio/cv/cv.html', { waitUntil: 'networkidle' });
  const h = await p.evaluate(() => document.body.scrollHeight);
  console.log('printable width px:', W, '| content mm:', (h/mmpx).toFixed(1), '| limit 273.0 | overflow mm:', (h/mmpx-273).toFixed(1));
  await b.close();
})();
