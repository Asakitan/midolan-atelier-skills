"""Apply a fixed guide rule to previously unseen drawings. No geometry changes.

Kite-Aster only. All underlying drawing data stay off the 3D build path.
Use a separate input file and a sealed list even when a plate is unusable.
"""
import argparse
from pathlib import Path

from pose_cards import HERE, read, issue, fit, Portrait, draw_curves
from charfit.guides import distinct_samples


GROUPS={'H':('H01','H02','H07','H18','H19','H21','H27','H32'),
        'J':('J03','J13')}
SAMPLE=sum(GROUPS.values(),())
RAILS={'U':('U08','U09','U12','U13','U15','U24','U26','U28'),'V':('V08','V10')}
GAUGE={'pupil.R','pupil.L','nose'}
CHECK={'up.R','low.R','up.L','low.L'}
GAP=.09
OBS=HERE/'series_guided.json'


def solve(views,shape,cfg,*,groups=GROUPS,missing=None):
    """Two camera estimates. No color support and no lid-height or floor clicks."""
    sample=sum(groups.values(),())
    absent=dict(missing or {})
    wanted=tuple(k for k in sample if k not in absent)
    if (tuple(v['id'] for v in views)!=wanted or cfg['edition']!='B' or set(absent)-set(sample)
            or set(sample)&(set(cfg['training'])|set(cfg['reserved']))):
        raise ValueError('Check the fixed cohort, skipped controls and enrolled subjects')
    model=Portrait(shape,cfg['style'])
    rows,sparse,cameras=[],[],{}
    for v in views:
        key=v['id']
        if v['role']!='test':
            raise ValueError('Do not reuse enrolled poses')
        missing=(GAUGE|{'chin'})-v['marks'].keys()
        if missing:
            absent[key]=sorted(missing)
            continue
        if set(v['register'])!=GAUGE:
            raise ValueError('Declare both cross centres and the nose tint before fitting')
        # The only screen curves used for the fit are one measured position
        # per available cheek. fit() constructs a restricted packet first.
        c=fit(v,cfg['conditioning'],model,use_ink=False,stations=(1./3.,))
        if set(c['input_marks'])&CHECK:
            raise ValueError('A withheld lid station leaked into registration')
        locations=distinct_samples(v,c['indices'],shared_marks=['chin'],gap=GAP)
        cameras[key]=dict(c,kept=locations)
        sparse.append(dict(v,pose=c['seed']))
        rows.append(dict(v,role='aligned',register=c['input_marks'],glb_frame=107+10*len(rows),
                         pose=c['pose'],look_deg=c['look_deg']))
    return dict(schema='aim-study/1',shape=shape,groups=groups,gap_D=GAP,
                cameras=cameras,views=rows,sparse=sparse,unregistered=absent,
                scope='Aster fixed. Camera and two-axis gaze only. Matched withheld samples.')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--rails',action='store_true',help='New U/V cohort: issue ONE camera set on A only')
    args=cli.parse_args()
    cfg=read(args.study/'recipe.json')
    shape=read(args.study/'solution.json')['stages']['joint']['params']
    if args.rails:
        if 'ridge_field' in read(args.study/'plan.json')['design']:
            cli.error('Use only the unmodified Aster to issue the frozen cameras')
        table=read(HERE/'series_rails.json')
        if table['schema']!='plate-rails/1':
            cli.error('Use the U and V observation table')
        result=solve(table['views'],shape,cfg,groups=RAILS,missing=table['unregistered'])
        result['scope']='One Aster registration, identical pose and gaze in all geometry variants.'
        result.pop('sparse')
    else:
        table=read(OBS)
        if table['schema']!='plate-guides/1':
            cli.error('Use the measured H and J guide set')
        result=solve(table['views'],shape,cfg)
    args.out.mkdir(exist_ok=False,parents=True)
    issue(args.out/'cards.json',result)
    draw_curves(args.out,shape,cfg['style'],result['views'])
    print(len(result['views']),'guided windows; unregistered:',result['unregistered'])


if __name__=='__main__':
    main()
