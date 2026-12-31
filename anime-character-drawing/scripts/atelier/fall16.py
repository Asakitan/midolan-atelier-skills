"""Projected curls share a standing-space map across the visible locks and lining."""
import numpy as np
from ruler14 import rise


def reshape(name, points):
    p = np.asarray(points, dtype=float)
    q = p.copy()
    if name not in ('HairShell', 'HairBack'):
        return q
    x, y, z = np.moveaxis(p, -1, 0)
    side, u = np.sign(x), np.abs(x)
    back = rise(y, 69., 130.)
    spine = back*rise(u, 98., 26.)*rise(z, 346., 583.)*rise(z, 720., 614.)
    q[..., 2] -= 31.*spine

    # Carry both projected points with actual tapered ends. Stagger their
    # depth so that the remote end does not saw through the near arc.
    wing = rise(u, 54., 112.)*rise(y, 39., 86.)
    fan = rise(z, 566., 627.)*rise(z, 725., 670.)
    q[..., 0] -= side*(5.*wing*fan*rise(u, 148., 94.)+
                       4.4*rise(u, 135., 165.)*rise(z, 586., 456.))
    q[..., 2] -= 15.*wing*fan
    q[..., 1] -= 10.*rise(y, 55., 122.)*rise(z, 492., 566.)*rise(z, 733., 659.)
    q[..., 1] += (4.-17.*side)*wing*fan*rise(y, 77., 130.)*rise(z, 566., 606.)
    lift = rise(u, 81., 157.)*rise(y, 75., 147.)*rise(z, 503., 566.)*rise(z, 632., 580.)
    q[..., 1] += (5.-28.*side)*lift
    q[..., 1] += (3.-3.*side)*rise(u, 88., 128.)*rise(y, 87., 128.)*rise(z, 595., 631.)*fan
    q[..., 2] -= 4.*lift

    # Roll the third wing into the lower mass. Its broad flank forms a long
    # tangent, not another tip. Release width below the waist, behind the cuff.
    bowl = rise(y, 83., 214.)*rise(z, 319., 400.)*rise(z, 563., 466.)
    q[..., 1] -= bowl*(21.+29.*rise(u, 111., 163.))
    q[..., 1] += 5.3*rise(y, 85., 165.)*rise(z, 423., 478.)*rise(z, 544., 478.)*rise(u, 66., 114.)
    swell = rise(u, 83., 137.)*rise(y, 70., 120.)*rise(z, 330., 389.)*rise(z, 479., 382.)
    waist = rise(u, 101., 142.)*rise(z, 465., 491.)*rise(z, 544., 487.)*rise(y, 70., 98.)
    q[..., 0] += side*(13.*swell-4.5*waist)
    q[..., 2] += 6.*rise(u, 117., 149.)*rise(z, 380., 430.)*rise(z, 459., 433.)

    # Tuck the short return behind the next section while maintaining the
    # sleeve channel. Curl the leading tips away from the passing wrist.
    # Alternate the returns in depth, so adjacent tips cannot trace the
    # same row of spikes. Keep the projection independent of the camera.
    upper = rise(z, 568., 600.)*rise(z, 672., 610.)
    belt = rise(z, 477., 530.)*rise(z, 596., 544.)
    ribs = rise(z, 422., 478.)*rise(z, 541., 484.)
    wrist = rise(z, 349., 408.)*rise(z, 469., 418.)
    shoe = rise(z, 316., 351.)*rise(z, 414., 369.)
    left, right = .5*(1.+side), .5*(1.-side)
    q[..., 1] -= 7.*left*rise(u, 67., 111.)*rise(u,156.,117.)*rise(y,77.,121.)*rise(z,523.,573.)*rise(z,611.,576.)
    root = rise(u, 41., 78.)*rise(y, 91., 15.)
    rounder = rise(u, 52., 109.)*rise(y, 126., 43.)
    lip = rise(u, 57., 109.)*rise(y, 144., 69.)
    tip = rise(u, 49., 89.)*rise(y, 124., 64.)
    q[..., 2] += root*(upper*8.*right+belt*9.*left) + 5.*rise(y,55.,24.)*root*(upper+belt)
    q[..., 2] += rounder*ribs*8.*right+lip*wrist*11.*left+tip*shoe*(3.+12.*right)
    q[..., 1] += root*(upper*(3.+12.*right)+belt*(4.+17.*left))
    q[..., 1] += rounder*ribs*(11.+17.*right)+lip*wrist*(3.+16.*left) + 13.*tip*shoe*right

    q[..., 2] -= 4.*rise(y, 62., 85.)*rise(y, 123., 103.)*rise(u, 91., 113.)*ribs
    low = (360.+4.*side-z)*tip*shoe
    q[..., 1] += .38*low
    q[..., 2] += .23*low

    # The long outward return leaves the centre and its root untouched.
    tail = rise(u, 23., 71.)*rise(u, 112., 83.)*rise(z, 386., 335.)*rise(y, 100., 141.)
    q[..., 0] += side*13.*tail
    q[..., 1] += (24.-2.*left)*tail
    q[..., 2] += (4.+3.*left)*tail
    crown = rise(z, 592., 646.)*rise(u, 93., 38.)
    return q + crown[..., None]*(p-q)
