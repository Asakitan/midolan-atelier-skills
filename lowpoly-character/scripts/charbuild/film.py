"""Capture named film gates from a trusted local viewer.mjs build. Optional Playwright."""
import argparse
import base64
import json
from pathlib import Path
import re

import numpy as np
from playwright.sync_api import sync_playwright


def capture(viewer, views, out):
    """Select existing presets through the public UI; no camera overrides or refitting."""
    rows=json.loads(views.read_text(encoding='utf-8-sig'))
    names=[v['name'] for v in rows]
    if (not names or len(set(n.casefold() for n in names))!=len(names) or
            any(not n or n.rstrip(' .')!=n or n.casefold()=='_viewport' or
                re.search(r'[<>:"/\\|?*\x00-\x1f]',n) or
                re.fullmatch(r'(?i)(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])',n.split('.')[0])
                for n in names)):
        raise ValueError('Use distinct preset names suitable for PNG filenames')
    out.mkdir(parents=True,exist_ok=False)
    report=dict(states={},errors=[],requests=[])
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(headless=True)
        context=browser.new_context(offline=True,viewport={'width':1360,'height':874})
        page=context.new_page()
        page.on('pageerror',lambda e:report['errors'].append(str(e)))
        page.on('console',lambda msg:report['errors'].append(msg.text) if msg.type=='error' else None)
        page.on('request',lambda r:report['requests'].append(r.url.split(':',1)[0])
                if r.url.startswith(('http:','https:')) else None)
        try:
            page.goto(viewer.resolve(strict=True).as_uri())
            page.wait_for_selector('body[data-ready="true"]',timeout=30000)
            choices=page.locator('#views')
            if choices.locator('option').all_text_contents()[1:]!=names:
                raise ValueError("Select the exact list used to build this viewer")
            page.screenshot(path=str(out/'_viewport.png'))
            for i,view in enumerate(rows):
                key=view['name']
                choices.select_option(str(i))
                state,px,png,gl_error=page.locator('canvas').evaluate("""canvas => [
                    JSON.parse(canvas.dataset.state),[canvas.width,canvas.height],
                    canvas.toDataURL('image/png').split(',')[1],canvas.getContext('webgl2').getError()]""")
                if gl_error or px!=state['size'] or any(
                    not np.allclose(view[k],state[k],atol=1.e-6,rtol=0.) for k in state if k in view):
                    raise ValueError(f'Inspect the GL state or film gate: {key} / {gl_error}')
                report['states'][key]=state
                (out/(key+'.png')).write_bytes(base64.b64decode(png,validate=True))
        finally:
            page.close()
            report['closed']=page.is_closed()
            context.close()
            browser.close()
            (out/'film.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    if report['errors'] or report['requests'] or not report['closed']:
        raise ValueError("Inspect film.json: playback, external resource or close failure")
    print(f"{len(rows)} windows, offline, no browser or GL errors")


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('viewer',type=Path)
    cli.add_argument('views',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    capture(args.viewer,args.views,args.out)
