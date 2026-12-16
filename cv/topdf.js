const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage();
  await p.goto('file:///home/user/joanne-portfolio/cv/cv.html', { waitUntil: 'networkidle' });
  await p.pdf({ path: 'Joanne_Rau_CV_PG_Brand_Intern.pdf', format: 'A4', printBackground: true });
  await b.close();
})();
