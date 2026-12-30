"""Draws a recorded run: the robot, and the reference motion as a clear blue figure 60 cm beside it."""
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter1d

import robot
from rotations import yaw

SIZE, VIEW, BAR = (1280, 720), (1280, 640), 80
RATE, VIDEO_RATE = 50, 25  # recorded poses and video frames per second
BESIDE_M = 0.6
INK, PALE, TEAL = (20, 35, 50), (244, 247, 250), (0, 134, 142)


def _studio(m):
    m.vis.global_.fovy = 33
    m.vis.quality.shadowsize = 4096
    m.vis.headlight.ambient[:] = [.49, .49, .51]
    m.vis.headlight.diffuse[:], m.vis.headlight.specular[:] = .34, .12
    m.vis.map.fogstart, m.vis.map.fogend, m.vis.map.zfar, m.vis.map.shadowclip = 2.6, 7.0, 100, 4.0
    m.vis.rgba.fog[:] = [*robot.SKY, 1]
    m.light_castshadow[0], m.light_type[0] = True, mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    m.light_diffuse[0], m.light_specular[0] = [.30, .30, .28], .22
    m.mat_reflectance[:] = m.mat_specular[:] = 0
    m.mat_texrepeat[:] = 1
    floor = int(np.flatnonzero(m.tex_type == mujoco.mjtTexture.mjTEXTURE_2D)[0])
    size = m.tex_height[floor], m.tex_width[floor], 3
    tile = m.tex_data[m.tex_adr[floor]:][:np.prod(size)].reshape(size)
    tile[:] = [206, 215, 222]
    tile[::len(tile) // 2, :] = tile[:, ::len(tile) // 2] = [151, 165, 179]
    dark = ("hip_roll", "shoulder_roll", "waist_roll", "ankle", "wrist", "head_pitch")
    for i in np.flatnonzero(m.geom_group == 2):
        m.geom_rgba[i, :3] = [.19, .27, .37] if any(d in m.mesh(m.geom_dataid[i]).name for d in dark) else [.77, .82, .9]


def _bar(motion, i, frames, reason):
    image = Image.new("RGB", (SIZE[0], BAR), PALE)
    draw = ImageDraw.Draw(image)
    big, small = ImageFont.load_default(24), ImageFont.load_default(17)
    draw.text((28, 12), f"Unitree R1, simulation: {motion.replace('_', ' ')}", INK, big)
    draw.text((28, 47), "Controller v0.3, no neural network", (88, 104, 120), small)
    draw.ellipse((770, 20, 784, 34), fill=(150, 160, 174))
    draw.text((792, 16), "Robot", INK, small)
    draw.ellipse((870, 20, 884, 34), fill=TEAL)
    draw.text((892, 16), "Reference, drawn 60 cm beside it", INK, small)
    draw.rounded_rectangle((770, 55, 1110, 61), 3, fill=(210, 218, 226))
    draw.rounded_rectangle((770, 55, 770 + max(6, 340 * (i + 1) // frames), 61), 3, fill=TEAL)
    ended = i >= frames - RATE // VIDEO_RATE and reason != "end"
    draw.text((1130, 47), "stopped" if ended else f"{i / RATE:5.2f} s", TEAL, small)
    return image


def render(path, poses, target, joint_index, motion, reason):
    m = robot.build("r1.xml", self_collision=False)
    d = mujoco.MjData(m)
    _studio(m)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation = np.degrees(yaw(target[0, 3:7])) + 130, -14
    side = np.array([np.sin(np.radians(camera.azimuth)), -np.cos(np.radians(camera.azimuth))])
    focus = gaussian_filter1d(poses[:, :3], .3 * RATE, axis=0, mode="nearest")
    focus[:, :2] -= side * BESIDE_M / 2
    focus[:, 2] = .66
    camera.distance = 3.1
    ghost = np.empty_like(poses)
    ghost[:, :7], ghost[:, joint_index] = target[:, :7], target[:, 7:]
    ghost[:, :2] = poses[:, :2] - side * BESIDE_M
    option = mujoco.MjvOption()
    option.geomgroup[:] = [1, 0, 1, 0, 0, 0]
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = range(0, len(poses), RATE // VIDEO_RATE)
    print(f"Rendering {len(frames)} frames, up to half a second each without a GPU", flush=True)
    writer = imageio_ffmpeg.write_frames(str(path), SIZE, fps=VIDEO_RATE, codec="libx264", quality=None, macro_block_size=1,
                                         output_params=["-crf", "19", "-preset", "medium", "-movflags", "+faststart"])
    writer.send(None)
    with mujoco.Renderer(m, VIEW[1], VIEW[0]) as renderer:
        for i in frames:
            camera.lookat[:] = focus[i]
            m.light_pos[0] = camera.lookat + [1.5, -1.6, 3.2]
            m.light_dir[0] = camera.lookat - m.light_pos[0]
            m.light_dir[0] /= np.linalg.norm(m.light_dir[0])
            d.qpos[:] = poses[i]
            mujoco.mj_forward(m, d)
            renderer.update_scene(d, camera=camera, scene_option=option)
            scene = renderer.scene
            scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = True
            scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
            shaded = Image.fromarray(renderer.render())
            scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            plain = Image.fromarray(renderer.render())
            shadow = ImageChops.subtract(plain, shaded).filter(ImageFilter.GaussianBlur(4))  # soft edges
            start = scene.ngeom
            d.qpos[:] = ghost[i]
            mujoco.mj_forward(m, d)
            mujoco.mjv_addGeoms(m, d, option, mujoco.MjvPerturb(), mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
            for geom in scene.geoms[start:scene.ngeom]:
                geom.rgba[:] = [.01, .72, .81, .2]
            frame = Image.new("RGB", SIZE)
            frame.paste(ImageChops.subtract(Image.fromarray(renderer.render()), shadow), (0, 0))
            frame.paste(_bar(motion, i, len(poses), reason), (0, VIEW[1]))
            writer.send(np.asarray(frame).tobytes())
    writer.close()
    print(f"Video: {path}")
