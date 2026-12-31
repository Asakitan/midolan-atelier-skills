"""Layered, arc-length guided silver locks, using the original 8-rail topology.

Replace an entire sweep instead of shifting isolated extreme vertices. This
keeps a round underside on the two outward flicks and a flowing transition
through the lower scallops, in both profile and three-quarter projection.
"""
import numpy as np

from air16 import _indices
from cascade import sweep
from fringe import LENS_U, LENS_H, sweep_axes
from ruler14 import rise


# Centre X/Y/Z and full span/relief per station; zero width at the free tip.
_LIFT={
    -7: (
        (-82, 85, 662, 48, 24), (-89.6, 90, 650.5, 46.1, 26.4), (-98.8, 95, 639, 44, 27.8),
        (-109.8, 100.2, 628.8, 41.2, 28), (-121.2, 106.2, 620.7, 38, 27.3), (-132.7, 113.2, 614.8, 34.2, 25.7),
        (-144.2, 121.2, 611.6, 29.9, 24.1), (-154.8, 130, 610.2, 24.9, 23.4), (-163.9, 139, 610.9, 19, 19.2),
        (-171.6, 147.6, 614, 11.7, 13.6), (-177.9, 154.8, 617.3, 6.2, 7.1), (-182.4, 161, 620.6, 0, 0)),
    -8: (
        (-83, 92, 632, 50, 32), (-90.4, 93.4, 622.5, 49, 33.1), (-99.2, 96.2, 611.2, 47.8, 34.1),
        (-109.4, 100.4, 600.4, 45.8, 34.7), (-121.4, 106.4, 589.1, 43.2, 35.1), (-135, 114.4, 577.8, 40.8, 34.9),
        (-149.2, 124.2, 568, 38, 33.3), (-164.2, 135.2, 559.9, 34.8, 30.4), (-178.7, 146.8, 554, 30.8, 27.4),
        (-193.6, 157.8, 551.1, 26, 26.3), (-206.5, 167.6, 551.7, 20.8, 23.6), (-217.3, 175.6, 555, 12.1, 17.7),
        (-225.8, 181.8, 558.9, 5.9, 9.4), (-232.3, 187, 564.3, 0, 0)),
    7: (
        (75, 78, 681, 48, 22), (81.3, 83.8, 669.3, 44.8, 24.2), (88, 88.6, 660.9, 41, 25.7),
        (95.5, 91.8, 654.3, 37.2, 27.1), (102.7, 94, 648.5, 33.8, 26.9), (109.2, 96, 642.8, 30.2, 24.3),
        (116.1, 98, 637.9, 26.8, 21.3), (122.8, 100.2, 634.2, 23, 19.2), (129.6, 103, 632.1, 19, 16.3),
        (135.9, 106, 631.5, 15, 12.8), (141.1, 109, 632, 10.8, 8.4), (144.9, 112, 633, 5.8, 4),
        (147.6, 115, 634.5, 0, 0)),
    8: (
        (73, 90, 647, 51, 29), (77.3, 91, 633.6, 49, 32.5), (83.1, 92, 621.4, 46.8, 35.5),
        (90.5, 93.2, 610.3, 44.2, 36.9), (98.9, 95.2, 600.3, 41.8, 35.7), (109.1, 98, 591, 39, 32.5),
        (119.5, 101, 582.8, 36, 28.5), (130, 104, 575.8, 33, 24.8), (139, 107, 570.3, 29.8, 22.3),
        (147, 110.2, 566.3, 26, 20.6), (154.4, 114, 564.1, 21.8, 17.9), (160.8, 117.8, 563.7, 17, 13.9),
        (166.3, 121, 564.4, 11.8, 9.7), (170.5, 124, 565.6, 6, 4.9), (173.7, 127, 567.1, 0, 0)),
}


# From root to tip: positive X, magnitude of negative X, depth, height, width, thickness, roll.
_TURNS={
 13: (
   (64.6,64.6,44.7,739,7.,1.8,9), (66.6,66.5,46.6,725,13.8,3.4,12),
   (69.6,69.5,48.6,711,19.2,5.0,18), (73.8,74.,49.4,697,24.5,7.5,25),
   (78.1,78.9,49.5,683,29.,10.,32), (82.3,83.6,48.4,670,32.,12.,38),
   (85.9,87.8,46.8,658,33.5,13.,43), (88.7,91.6,44.9,647,33.,13.8,46),
   (90.4,94.,42.8,637,30.5,14.,48), (90.5,94.5,40.9,629,26.4,13.,49),
   (89.,93.4,39.2,622.3,20.,10.,50), (86.8,90.9,37.6,616.6,13.2,7.4,50),
   (83.9,87.7,36.3,612.,7.5,4.3,49), (80.6,84.,35.1,608.3,2.95,1.65,47),
   (77.,80.,34.,605.,0.,0.,46)),
 14: (
   (68.5,68.5,52.,701.5,8,2,17), (73.,73.3,58.,685,13,4,21),
   (77.6,78.3,64.,669,17,6.8,25), (82.2,83.6,68.,653,20,9,29),
   (87.7,89.4,69.,638,24,12,34), (94.,96.8,66.3,623,29,14,37),
   (100.2,104.7,62.,609,34,16.5,39), (105.3,111.7,57.3,596,37,18,40),
   (108.5,116.9,54.1,586.7,37,19,40), (109.,118.8,52.,578.4,31.5,17,39),
   (106.6,116.8,50.4,571.1,23,13,38), (102.8,112.9,49.1,565.1,15.7,9.,37),
   (98.2,108.1,47.9,560.2,9.,5.2,36), (93.2,103.5,46.7,556.4,3.6,2.,35),
   (88.,99.,45.5,553.2,0.,0.,34)),
}


# Width, depth, starting normal, widest station, roll, root blend, spline.
# 9 rounds the long outer return, 10--12 overlap under it; 13--17 turn
# *in* over the lining. 18 and 19 are the non-mirrored central brushes.
_CURVES={
    -9: (59.0, 32.0, (-1, 0.2, 0.0), 0.57, 11.0, (0.15, 0.55), (
        (-68, 73, 675), (-83, 79, 642), (-105, 84, 610), (-137, 103, 572),
        (-158, 119, 551), (-174, 131, 528), (-180, 139, 505), (-177, 141, 483),
        (-168, 135, 465), (-150, 119, 449), (-131, 102, 444))),
    9: (61.0, 32.0, (1, 0.22, 0.0), 0.57, -12.0, (0.15, 0.55), (
        (68, 73, 675), (80, 78, 648), (91, 79, 618), (111, 81, 581),
        (124, 103, 554), (136, 119, 533), (142, 129, 512), (139, 133, 493),
        (129, 126, 476), (114, 112, 465))),
    -10: (48.0, 24.0, (-1, 0.46, 0.0), 0.6, -7.0, (0.18, 0.46), (
        (-76, 84, 626), (-99, 92, 584), (-132, 120, 554), (-156, 139, 529),
        (-169, 155, 505), (-176, 164, 482), (-177, 169, 461), (-187, 174, 446),
        (-203, 180, 449))),
    -11: (57.0, 27.0, (-1, 0.45, 0.0), 0.6, 13.0, (0.18, 0.46), (
        (-84, 73, 604), (-118, 85, 575), (-136, 124, 534), (-141, 150, 489),
        (-158, 161, 447), (-172, 153, 408), (-169, 137, 373), (-149, 120, 349),
        (-118, 109, 343))),
    -12: (46.0, 22.0, (-1, 0.64, 0.0), 0.6, -11.0, (0.18, 0.46), (
        (-91, 85, 542), (-123, 126, 509), (-143, 157, 470), (-149, 164, 432),
        (-142, 158, 389), (-124, 145, 360), (-101, 126, 344), (-83, 114, 339))),
    10: (54.0, 26.0, (1, 0.45, 0.0), 0.6, 8.0, (0.18, 0.46), (
        (73, 83, 626), (98, 95, 569), (130, 122, 520), (145, 138, 478),
        (157, 144, 451), (172, 150, 441), (188, 155, 448))),
    11: (57.0, 25.0, (1, 0.39, 0.0), 0.6, -11.0, (0.18, 0.46), (
        (78, 71, 603), (114, 88, 553), (135, 108, 504), (138, 124, 471),
        (146, 125, 439), (156, 113, 409), (156, 107, 383), (142, 101, 362),
        (112, 95, 351))),
    12: (51.0, 25.0, (1, 0.64, 0.0), 0.6, 9.0, (0.18, 0.46), (
        (85, 85, 542), (119, 119, 505), (139, 145, 470), (149, 149, 429),
        (154, 143, 391), (145, 138, 362), (125, 128, 341), (105, 117, 335),
        (88, 110, 336))),
    -15: (57.0, 23.0, (-1, -0.44, 0.0), 0.6, 6.0, (0.09, 0.45), (
        (-91, 61, 624), (-111, 71, 586), (-131, 77, 547), (-139, 82, 514),
        (-134, 81, 493), (-119, 77, 471), (-101, 76, 461))),
    -16: (59.0, 26.0, (-1, -0.39, 0.0), 0.53, 7.0, (0.09, 0.45), (
        (-121, 69, 583), (-134, 101, 540), (-148, 114, 501), (-153, 110, 464),
        (-144, 101, 441), (-129, 91, 427), (-106, 83, 422))),
    -17: (58.0, 24.0, (-1, -0.34, 0.0), 0.53, 5.0, (0.09, 0.45), (
        (-131, 113, 507), (-148, 125, 464), (-162, 129, 423), (-165, 124, 388),
        (-153, 114, 363), (-134, 100, 351), (-111, 93, 351))),
    15: (51.0, 24.0, (1, -0.41, 0.0), 0.64, -7.0, (0.09, 0.45), (
        (82, 57, 624), (103, 66, 597), (120, 72, 569), (123, 70, 548),
        (117, 68, 530), (105, 67, 518), (89, 67, 508))),
    16: (57.0, 29.0, (1, -0.36, 0.0), 0.55, -8.0, (0.09, 0.45), (
        (102, 67, 584), (115, 76, 546), (132, 81, 518), (138, 78, 491),
        (129, 76, 471), (115, 73, 456), (98, 72, 451))),
    17: (57.0, 26.0, (1, -0.34, 0.0), 0.53, -7.0, (0.09, 0.45), (
        (123, 95, 505), (139, 108, 478), (150, 119, 447), (150, 115, 412),
        (144, 109, 387), (128, 103, 368), (106, 95, 366))),
    18: (83.0, 32.0, (0.02, 1.0, 0.0), 0.63, 2.0, (0.23, 0.57), (
        (-10, 90, 597), (-17, 116, 525), (-16, 127, 467), (-3, 145, 403),
        (8, 150, 364), (11, 148, 335), (6, 141, 315), (-8, 132, 301),
        (-27, 123, 295))),
    19: (63.0, 27.0, (0.28, 1.0, 0.0), 0.56, -10.0, (0.23, 0.57), (
        (4, 118, 467), (28, 132, 436), (55, 138, 410), (88, 138, 391),
        (112, 138, 371), (117, 137, 343), (108, 133, 320), (92, 128, 306),
        (69, 124, 302))),
}


def reshape(points):
    q = np.array(points, dtype=float, copy=True)
    codes = _indices()
    if q.shape != (len(codes),3):
        raise ValueError('Use the complete neutral back sweep')
    for key,rows in _LIFT.items():
        data = np.asarray(rows)
        idx = np.flatnonzero(codes==key)
        # Parallel-transport one section across the turn. Never open the
        # diagonal on a folded return or give the tip eight different ends.
        a,b = sweep_axes(data[:,:3],across=np.array([.565,-.825*np.sign(key),0.]))
        nib = data[:,None,:3]+.5*(data[:,3,None,None]*a[:,None]*LENS_U[None,:,None]+
                                  data[:,4,None,None]*b[:,None]*LENS_H[None,:,None])
        target = idx[-8*(len(rows)-1)-1:-1]
        rings = q[target].reshape(-1,8,3)
        rings += (nib[:-1]-rings)*rise(np.arange(len(rings)),0.,3.)[:,None,None]
        q[target] = rings.reshape(-1,3)
        q[idx[-1]] = nib[-1,0]

    # Across the bend of the first right wing, smooth the rails together.
    # The upper rim must descend all the way into the exposed section:
    # a single reverse tangent is enough to leave an ink spur on the hull.
    wing = np.flatnonzero(codes==7)[:-1].reshape(-1,8)
    rib = wing[7:11]
    gain = np.array([.15,.24,.32,.20])[:,None,None]
    q[rib] += gain*np.diff(q[wing[6:12]],n=2,axis=0)
    q[rib,2] += np.array([.6,.3,-.75,-1.6])[:,None]

    # Only the screen-left second flick. Compact the outer half in X,
    # leaving both height and depth intact. The tip keeps its tangent;
    # a smoothstep with derivative zero at each end avoids a kink.
    outer = codes == -8
    q[outer,0] += 18.3*rise(-q[outer,0],142.,232.3)

    # Form the nested shoulder leaves as two independent sweeps. Blending
    # a complete sweep into the old turn had compressed the middle rings.
    for key,rows in _TURNS.items():
        x,left,y,z,w,d,tilt = np.array(rows,float).T
        a = np.deg2rad(tilt)
        for sign in (-1,1):
            ids = np.flatnonzero(codes==key*sign)
            path = np.column_stack([x if sign==1 else -left,y,z])
            path[0] = q[ids[:8]].mean(0)
            across = np.column_stack([-np.sin(a),-sign*np.cos(a),np.zeros_like(a)])
            side,normal = sweep_axes(path,across=across)
            section = path[:,None]+.5*(w[:,None,None]*LENS_U[None,:,None]*side[:,None]+
                                       d[:,None,None]*LENS_H[None,:,None]*normal[:,None])
            if sign==1 and key==14:
                # Restore the outer arch, not the hidden overlap with 13.
                swell = np.array([1.,3.9,7.9,8.,6.,3.1,1.2])
                section[3:10,:,0] += swell[:,None]*((1.-LENS_U)*.5)**1.48
            q[ids[8:-1]] = section[1:-1].reshape(-1,3)
            q[ids[-1]] = path[-1]

    for key,(w,d,axis,belly,roll,blend,guide) in _CURVES.items():
        idx = np.flatnonzero(codes==key)
        rings = q[idx[:-1]].reshape(-1,8,3)
        n = len(rings)+1
        nib = sweep(guide,w,d,axis,belly,roll,n)
        t = 1.-(1.-np.linspace(0.,1.,n))**1.32
        rings += (nib[:-1]-rings)*rise(t[:-1],*blend)[:,None,None]
        q[idx[:-1]] = rings.reshape(-1,3)
        q[idx[-1]] = nib[-1,0]

    # Tuck the root of 15 below 14. The buried first ring stays anchored;
    # let the offset fall to zero before the exposed edge.
    heel = np.flatnonzero(codes==15)[8:40]
    q[heel,1] += np.repeat([2.,3.15,1.9,.55],8)

    _lower_fall(q,codes)
    _side_seams(q,codes)
    return q


def _rings(codes,key):
    """Vertex addresses on the eight rails, excluding the single welded tip."""
    return np.flatnonzero(codes==key)[:-1].reshape(-1,8)


def _lower_fall(q,codes):
    """Order the long returns over the hem, without moving the root stitch."""
    keep = codes==5
    x,y,z = q[keep].T
    # Keep this panel under the exposed lip of 19, clear of the skirt
    # and of the outer surface of 17. Compress towards its support plane.
    x += 14.*rise(x,86.,112.)*rise(z,446.,390.)*rise(z,338.,366.)
    seat = rise(z,474.,417.)*rise(z,312.,351.)
    q[keep,0] = x-.24*np.maximum(x-79.,0.)*seat
    q[keep,1] = y-.59*(y-96.)*seat

    # Opposite side: tuck the short end under 18 instead of leaving a
    # triangular sliver between two long curls on the dark skirt.
    keep = codes==-5
    x,y,z = q[keep].T
    x -= 10.*rise(z,427.,367.)*rise(x,-89.,-127.)
    q[keep,0] = x+2.2*rise(z,373.,331.)*rise(x,-74.,-43.)
    q[keep,2] = z+21.*rise(z,385.,320.)*rise(x,-84.,-42.)
    keep = abs(codes)==3
    x,y,z = q[keep].T
    q[keep,1] += 8.*rise(z,472.,382.)*rise(y,136.,154.)
    keep = codes==18
    x,y,z = q[keep].T
    curtain = rise(z,445.,386.)*rise(z,304.,351.)
    q[keep,0] += (20.*rise(x,3.,43.)-7.*rise(x,-6.,-29.))*curtain
    centre = _rings(codes,18)[11:17]
    depth = np.array([1.5,5.4,8.3,8.7,5.8,1.6])
    q[centre,0] -= depth[:,None]*rise(-q[centre,0],2.,14.)

    # Round the exposed lip of 19 as it takes over from 4 and covers
    # the hidden tip of 12. The other five rails do not move.
    ribs = _rings(codes,19)[5:12]
    drift = np.array([[-2.38,1.25,1.22],[-7.71,1.37,1.78],[-10.22,1.38,.5],
                      [-6.43,.53,-.59],[-6.1,0.,-.31],[-5.47,0.,0.],[-3.16,0.,.20]])
    lip = np.array([1.,.46,0.,0.,0.,0.,0.,.46])
    q[ribs] += drift[:,None]*lip[None,:,None]

    # The fourth leaf passes under 2 at the shoulder, then over 19 at
    # the waist. Give it a descending arc rather than a horizontal shelf.
    keep = codes==4
    x,y,z = q[keep].T
    lap = rise(x,111.,85.)*rise(z,414.,445.)*rise(z,495.,465.)
    q[keep,0] -= 8.9*lap
    q[keep,1] -= 7.15*lap
    ribs = _rings(codes,4)[11:]
    q[ribs[1:],1] += np.array([1.3,3.4,6.7,9.7,12.3,13.4])[:,None]
    arch = np.array([1.3,7.5,11.8,12.6,9.5,4.,.6])
    release = np.array([0.,.2,.6,1.,-.7,-2.1,-2.8])
    q[ribs,2] += release[:,None]+arch[:,None]*(.5+.5*LENS_U)
    tip = np.flatnonzero(keep)[-1]
    q[tip] += [0.,14.,-3.]


def _side_seams(q,codes):
    """Interleave the two side returns without widening the flying ends."""
    def comb(key,start,rail,x,y=None):
        ids = _rings(codes,key)[start:start+len(x)]
        q[ids,0] += np.outer(x,rail)
        if y is not None:
            across = rail if key==-11 else rail*(.16+1.18*np.maximum(0.,-LENS_H))
            q[ids,1] += np.outer(y,across)
    inside = .5+.5*LENS_U
    comb(-11,5,1.-inside,[-.3,-.8,-1.2,-1.,-.5,0.],[1.5,5.,9.,8.,4.,1.])
    comb(-12,4,inside,[.5,4.3,9.55,8.15,4.,1.5,.4],[1.,6.,10.,12.,10.,6.,2.])
    flank = np.clip(.28+.54*LENS_U+.54*LENS_H,0.,1.)
    comb(11,7,flank,[.15,.75,1.7,1.85,1.,.4,.1])
    comb(12,4,flank,[.25,1.15,2.9,4.3,3.,.85,-.25,-.65,-.25])
