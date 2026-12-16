const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const mm=96/25.4;
  const p = await b.newPage({ viewport:{width:Math.round(210*mm), height:Math.round(297*mm)}, deviceScaleFactor:2 });
  await p.emulateMedia({media:'print'});
  await p.goto('file:///home/user/joanne-portfolio/cv/cv.html',{waitUntil:'networkidle'});
  await p.screenshot({ path:'preview.png', fullPage:true });
  await b.close();
})();
