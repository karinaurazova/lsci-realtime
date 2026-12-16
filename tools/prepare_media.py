"""Create a small English gallery and a two-second preview from local derivatives."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path('/tmp')/'lsci-media-mpl'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path('/tmp')/'lsci-media-cache'))
import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--flow-dir',type=Path,required=True)
    p.add_argument('--preview',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('docs/media'))
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    font=font_manager.findfont('DejaVu Sans')
    title=ImageFont.truetype(font,20);small=ImageFont.truetype(font,16)
    gradient=np.rint(np.linspace(255,0,512)).astype('u1')
    bar=cv2.applyColorMap(gradient[:,None],cv2.COLORMAP_JET)[...,::-1]
    bar=np.repeat(bar,20,axis=1)
    panels=[];entries=[]
    for rec,label,name in [('123545','Reference','reference-flow-index'),
                            ('123952','Low signal','low-signal-flow-index'),
                            ('130642','Motion / illumination stress','motion-stress-flow-index')]:
        path=a.flow_dir/f'{rec}_BFI_RAINBOW.png'
        raw=Image.open(path).convert('RGB');assert raw.size==(512,512)
        im=Image.new('RGB',(644,604),'white');im.paste(raw,(16,76));im.paste(Image.fromarray(bar),(552,76))
        d=ImageDraw.Draw(im)
        d.text((322,15),'Relative flow index (a.u.)',font=title,fill='#142434',anchor='mt')
        d.text((322,45),f'{label} | {rec}',font=small,fill='#465466',anchor='mt')
        d.rectangle((551,75,572,588),outline='#333333')
        for value in [0,500,1000,1500,2000]:
            y=76+511*(2000-value)/2000
            d.line((572,y,577,y),fill='black')
            d.text((583,y),str(value),font=small,fill='black',anchor='lm')
        target=a.output/f'{name}.png';im.save(target,dpi=(150,150),optimize=True)
        assert np.array_equal(np.asarray(im)[76:588,16:528],np.asarray(raw))
        panels.append(im)
        entries.append(dict(file=target.name,recording=rec,map_pixels_unchanged=True,
                            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            method='Offline aligned temporal median21 of formed native-derived K7; index from aggregate K; not a streaming AS3 result.'))
    gallery=Image.new('RGB',(3*644+2*16,604),'white')
    for i,im in enumerate(panels):gallery.paste(im,(i*660,0))
    gallery.save(a.output/'gallery.png',optimize=True)
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    mp4=a.output/'causal-preview-2s.mp4';gif=a.output/'causal-preview-2s.gif'
    subprocess.run([ffmpeg,'-y','-loglevel','error','-ss','0.4','-i',str(a.preview),'-t','2',
                    '-an','-map_metadata','-1','-vf','scale=256:256:flags=lanczos','-c:v','libx264','-preset','fast',
                    '-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(mp4)],check=True)
    subprocess.run([ffmpeg,'-y','-loglevel','error','-i',str(mp4),'-filter_complex',
                    '[0:v]fps=10,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3',
                    '-loop','0',str(gif)],check=True)
    v=cv2.VideoCapture(str(mp4));frames=int(v.get(cv2.CAP_PROP_FRAME_COUNT));fps=v.get(cv2.CAP_PROP_FPS);v.release()
    assert frames==50 and fps==25.
    with Image.open(gif) as g:assert g.n_frames==20
    entries.append(dict(files=[mp4.name,gif.name],source_recording='123545',start_s=.4,duration_s=2.,
                        size=[256,256],mp4_frames=50,mp4_fps=25,gif_frames=20,gif_fps=10,
                        method='Causal AS3 replay of cached formed K maps. RAW K computation was offline. No camera-to-screen claim.'))
    (a.output/'provenance.json').write_text(json.dumps(dict(colour_limits=[0,2000],units='arbitrary units',
        palette='OpenCV JET; black means invalid data',assets=entries),indent=2))
    for path in a.output.iterdir():assert path.stat().st_size<3_000_000
    print('Gallery and two-second preview prepared; no full recordings copied.')


if __name__=='__main__':main()
