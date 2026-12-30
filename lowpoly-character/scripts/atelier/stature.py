"""Apply the shared neutral-to-standing fit once, after atlas painting."""
import json

import numpy as np

import arm_plan
import bodice
from hand_form import WRIST, LEVELS, digit_plan
from foot_plan import lengthen_sole

from lowpoly import SCALE
from master import M
from orbits import EYES
from proportions import STANDING, SIM, shape


def read_plan(file):
    """Reject an obsolete drawing before building or unwrapping any garments."""
    fit=json.loads(file.read_text(encoding='utf8'))
    digits=digit_plan()
    samples=np.vstack([digits.thumb[None],digits.joints]).reshape(-1,3)
    finger=shape(np.array(arm_plan.mount_hand(samples,WRIST)),'Hands').reshape(5,4,3)
    fields=[(fit['finger_axes'],finger),(fit['finger_stations'],LEVELS),
            (fit['arm'],arm_plan.JOINTS),(fit['binding'],arm_plan.BINDING),
            (fit['cuff'],arm_plan.HEM),(fit['white_arc'],bodice.SAG),
            (fit['eye'],STANDING.sheet_eye_z)]
    if fit['schema']!='midolan.figure/2' or any(not np.allclose(x,y) for x,y in fields):
        raise ValueError('Standing controls have changed. Redraw the body study first.')
    return fit


def foot_fit(placed,foot):
    """Translate the forward end below the ankle, never scale the figure."""
    result=lengthen_sole(placed,foot['extra'])
    y=result[result[:,2]<51.,1]
    observed=[float(y.max()),float(y.min()),float(np.ptp(y))]
    expected=[foot[key] for key in ('heel','toe','length')]
    if not np.allclose(observed,expected,rtol=0.,atol=.05):
        raise ValueError(f'Foot projection {observed} does not match sketch {expected}')
    return result


def place(objects,plan=None):
    for obj in objects:
        vertices=obj.data.vertices
        data=np.empty(3*len(vertices),dtype='f')
        vertices.foreach_get('co',data)
        if obj.name in EYES:
            # These vertices are already relative to C. The same isotropic
            # scale applies to every meridian, including the hidden hemisphere.
            data*=SIM
            side=-1 if obj.name==EYES[0] else 1
            obj.location=STANDING.sheet(STANDING.centre(side))*SCALE
            for field in ('eye_radius_m','iris_distance','iris_radius'):
                obj[field]*=SIM
        else:
            points=shape(data.reshape(-1,3).astype(float)/SCALE,obj.name)
            if obj.name=='Hands':
                obj['digit_stations']=[float(t) for t in plan['finger_stations']]
            if obj.name=='Legs':
                points=foot_fit(points,plan['foot'])
                obj['sole_extension_m']=plan['foot']['extra']*SCALE
                obj['sole_length_m']=plan['foot']['length']*SCALE
            data[:]=(points*SCALE).ravel()
        vertices.foreach_set('co',data)
        obj.data.update()
        if obj.name=='Head':
            obj['drawing_ipd']=M.distance
            obj['sphere_radius_m']=STANDING.radius*STANDING.k*SCALE
            obj['eye_line_m']=STANDING.sheet_eye_z*SCALE
            obj['cranium_origin_m']=list(map(float,STANDING.sheet([0.,0.,0.])*SCALE))


def lens_frame(head):
    """Read the saved calibration so a previous release stays comparable."""
    origin=np.asarray(head['cranium_origin_m'])/SCALE
    factor=float(head['sphere_radius_m'])/(M.radius*M.k*SCALE)
    return origin,factor
