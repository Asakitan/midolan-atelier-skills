"""v015 Non-Color roughness -> paper studio; apply once to one float channel."""
import numpy as np


def roughness(values):
    """All 15 occupied eight-bit codes stay distinct. RGB share this result."""
    keys = (0, 66, 82, 128, 191, 222, 255)
    tone = (0, 149, 164, 176, 198, 222, 255)
    lut = np.rint(np.interp(np.arange(256), keys, tone)).astype(np.float32)
    # Only empty atlas gutters are zero. Guard distant mips against a mirror
    # return; 184 is next to the occupied median 185, but not a material code.
    lut[0] = 184
    return (lut/255.)[np.rint(values*255.).astype(np.uint8)]


def pack_map(target):
    """Remap data values, never a display transform. Preserve all material links."""
    import bpy
    src=bpy.data.images['Midolan_Roughness']
    if tuple(src.size)!=(4096,4096) or src.colorspace_settings.name!='Non-Color':
        raise ValueError('Use the original neutral linear data map')
    pixels=np.empty((4096**2,4),'f')
    src.pixels.foreach_get(pixels.ravel())
    pixels[:,:3]=roughness(pixels[:,0])[:,None]
    image=bpy.data.images.new('Paper roughness',4096,4096,alpha=False,is_data=True)
    image.pixels.foreach_set(pixels.ravel())
    image.filepath_raw=str(target)
    image.file_format='PNG'
    image.save()
    image.pack()
    src.user_remap(image)
    bpy.data.images.remove(src)
    image.name='Midolan_Roughness'
