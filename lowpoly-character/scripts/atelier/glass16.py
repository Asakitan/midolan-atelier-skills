"""Two held drawings followed by the seven original half-frame camera tracks."""
from light15 import ease, lens_basis


def _lens(yaw, pitch, shift, z, height):
    # Horizontal lead follows the paper, never the actor's bouncing wrists.
    pose = (yaw,pitch,0.)
    x,y,_ = lens_basis(pose)[0]
    return pose,(shift*x,shift*y,z),height


def shot(i,f):
    """One camera holds through each cut. Both lock for the complete turn."""
    if i in (7,8):
        # Still key, travelling lens. Begin at the drawing's exact orientation.
        from cel16 import VIEWS
        u=ease(f,12.,85.)
        if i==7:
            a,b=VIEWS['I00']
            a,b=a-13.*u,b+1.5*u
            return _lens(a,b,-9.+13.*u,437.,1048.),_lens(a,b,-3.+11.*u,760.,330.)
        a,b=VIEWS['I04']
        a,b=a-23.*u,b+5.*u
        return _lens(a,b,19.+13.*u,437.,1048.),_lens(a,b,16.+10.*u,643.,539.)
    t = ease(f,3.,117.)
    if i in (4,5):
        # Carry the wide arc across the change of gait. The insert shows
        # back locks, then arm recovery, and lands on the fixed turn lens.
        u = ease(f+(120. if i==5 else 0.),3.,182.)
        main = (25.+58.*u,4.5+1.1*u,-5.-6.*u)
        if i==4:
            close = (145.-9.*t,2.3,-21.,540.,716.)
        else:
            close = (33.+6.*t,1.5,-17.*(1.-t),538.+2.*t,734.-12.*t)
    elif i==6:
        main = (0.,4.2,0.)
        close = (39.,1.5,0.,540.,722.)
    elif i==0:
        # Head and collar, not a pair of cuffs cut at the knuckles.
        main = (-10.*t,4.2,0.)
        close = (6.5-9.*t,.5,4.*t,770.,246.)
    elif i in (1,2):
        # One arc for both greetings; settle before the left wink at +65.
        u = ease(f+(120. if i==2 else 0.),64.,169.)
        main = (-10.+25.*u,4.2,0.)
        close = (-13.5+32.5*u,1.,-32.+34.*u,612.,608.)
    elif i==3:
        # Frame the falling hands, hem and both foot contacts as one gesture.
        main = (15.+10.*t,4.2+.3*t,-5.*t)
        close = (43.+17.*t,5.2,-38.,242.,566.)
    else:
        raise IndexError(i)
    return _lens(*main,437.,1048.),_lens(*close)
