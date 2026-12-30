"""One paper camera for the drawing and Blender's independently rendered views."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    centre: tuple
    scale: float
    yaw: float = 0.
    pitch: float = 0.
    distance: float = 0.     # zero selects a parallel camera
    height: float = 418.

    def __call__(self, points):
        x,y,z=np.moveaxis(np.asarray(points,float),-1,0)
        a,b=np.deg2rad([self.yaw,self.pitch])
        across=np.cos(a)*x-np.sin(a)*y
        q=-np.sin(a)*x-np.cos(a)*y
        down=np.sin(b)*q-np.cos(b)*(z-self.height)
        depth=np.cos(b)*q+np.sin(b)*(z-self.height)
        k=self.scale
        if self.distance:
            if (depth>=self.distance).any():
                raise ValueError('A point is on or behind the eye')
            k=k*self.distance/(self.distance-depth)
        return np.stack([self.centre[0]+across*k,self.centre[1]+down*k,depth],-1)

    @property
    def horizon(self):
        return self.centre[1]-self.distance*self.scale*np.tan(np.radians(self.pitch))


@dataclass(frozen=True)
class _Lens(Camera):
    """Aim the optical axis at the study instead of panning a full figure."""
    aim: tuple = (0.,0.)

    def __call__(self,points):
        return super().__call__(np.asarray(points)-[*self.aim,0.])


HEEL_REGION = ((0.,-11.,28.),113.,69.)
COLUMNS = (226.,640.,1054.)
WINDOWS = ((137,564),(700,1146))
HALF_WIDTH = 190
CENTRE_Y = ((362.,362.,362.),(1071.,1012.,936.))


def closeups(index,palm,midfoot):
    """Same three hand / three foot stations for the brush and the model."""
    x=COLUMNS[index]
    yaw,pitch,distance = [(-90.,0.,0.),(-51.,24.,460.),(84.,-8.,460.)][index]
    hand = _Lens((x,CENTRE_Y[0][index]),4.56,yaw,pitch,distance,398.,tuple(palm[:2]))
    yaw,pitch,distance = [(90.,0.,0.),(38.,30.,580.),(0.,64.,580.)][index]
    foot = _Lens((x,CENTRE_Y[1][index]),3.91,yaw,pitch,distance,0.,tuple(midfoot))
    return hand,foot
