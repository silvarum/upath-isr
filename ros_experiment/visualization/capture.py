"""Record actual Gazebo and RViz X11 windows, including under Xwayland/Weston."""
import ctypes as c
from bisect import bisect_right
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time
from PIL import Image, ImageDraw, ImageFont, ImageOps


class XImage(c.Structure):
    _fields_ = [(name, kind) for name, kind in [
        ('width', c.c_int), ('height', c.c_int), ('xoffset', c.c_int),
        ('format', c.c_int), ('data', c.c_void_p), ('byte_order', c.c_int),
        ('bitmap_unit', c.c_int), ('bitmap_bit_order', c.c_int),
        ('bitmap_pad', c.c_int), ('depth', c.c_int), ('bytes_per_line', c.c_int),
        ('bits_per_pixel', c.c_int), ('red_mask', c.c_ulong),
        ('green_mask', c.c_ulong), ('blue_mask', c.c_ulong)]]


@lru_cache(maxsize=1)
def x11_connection():
    lib = c.CDLL('libX11.so.6')
    lib.XOpenDisplay.restype = c.c_void_p
    display = lib.XOpenDisplay(os.environ.get('DISPLAY', ':0').encode())
    if not display:
        raise RuntimeError('Cannot open X display')
    lib.XDefaultRootWindow.argtypes = [c.c_void_p]
    lib.XDefaultRootWindow.restype = c.c_ulong
    lib.XQueryTree.argtypes = [c.c_void_p, c.c_ulong, c.POINTER(c.c_ulong),
                              c.POINTER(c.c_ulong), c.POINTER(c.POINTER(c.c_ulong)),
                              c.POINTER(c.c_uint)]
    lib.XFetchName.argtypes = [c.c_void_p, c.c_ulong, c.POINTER(c.c_char_p)]
    lib.XFree.argtypes = [c.c_void_p]
    lib.XGetGeometry.argtypes = [c.c_void_p, c.c_ulong, c.POINTER(c.c_ulong),
                                *([c.POINTER(c.c_int)] * 2),
                                *([c.POINTER(c.c_uint)] * 4)]
    lib.XGetImage.argtypes = [c.c_void_p, c.c_ulong, c.c_int, c.c_int,
                             c.c_uint, c.c_uint, c.c_ulong, c.c_int]
    lib.XGetImage.restype = c.POINTER(XImage)
    lib.XDestroyImage.argtypes = [c.POINTER(XImage)]
    lib.XCloseDisplay.argtypes = [c.c_void_p]

    return lib, display


def screenshot(title_fragment='Gazebo Sim'):
    lib, display = x11_connection()

    def find(window):
        name = c.c_char_p()
        if lib.XFetchName(display, window, c.byref(name)) and name.value:
            title = name.value.decode(errors='replace')
            lib.XFree(name)
            if title_fragment.casefold() in title.casefold():
                root, x, y = c.c_ulong(), c.c_int(), c.c_int()
                w, h, border, depth = c.c_uint(), c.c_uint(), c.c_uint(), c.c_uint()
                lib.XGetGeometry(display, window, c.byref(root), c.byref(x), c.byref(y),
                                 c.byref(w), c.byref(h), c.byref(border), c.byref(depth))
                if w.value > 400 and h.value > 400:
                    return window
        parent, root, children, count = c.c_ulong(), c.c_ulong(), c.POINTER(c.c_ulong)(), c.c_uint()
        lib.XQueryTree(display, window, c.byref(root), c.byref(parent), c.byref(children), c.byref(count))
        ids = [children[i] for i in range(count.value)]
        if children:
            lib.XFree(children)
        for child in ids:
            result = find(child)
            if result:
                return result

    window = window_cache.get(title_fragment)
    if window is None:
        window = find(lib.XDefaultRootWindow(display))
        if not window:
            return None
        window_cache[title_fragment] = window
    if window:
        root, x, y = c.c_ulong(), c.c_int(), c.c_int()
        w, h, border, depth = c.c_uint(), c.c_uint(), c.c_uint(), c.c_uint()
        lib.XGetGeometry(display, window, c.byref(root), c.byref(x), c.byref(y),
                         c.byref(w), c.byref(h), c.byref(border), c.byref(depth))
        raw = lib.XGetImage(display, window, 0, 0, w, h, c.c_ulong(-1), 2)
        if not raw:
            return None
        try:
            data = raw.contents
            if data.bits_per_pixel != 32 or data.byte_order != 0:
                raise RuntimeError('Unsupported X11 pixel format')
            return Image.frombytes('RGB', (data.width, data.height),
                                   c.string_at(data.data, data.bytes_per_line * data.height),
                                   'raw', 'BGRX', data.bytes_per_line).copy()
        finally:
            lib.XDestroyImage(raw)


window_cache = {}


def atomic_image(frame, path):
    temporary = path.with_name(path.stem + '.tmp' + path.suffix)
    frame.save(temporary, compress_level=1)
    os.replace(temporary, path)


@lru_cache(maxsize=1)
def fonts():
    path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    return ImageFont.truetype(path, 23), ImageFont.truetype(path, 15)


def paired_frame(gazebo, rviz, scenario, state):
    """Compose two captured applications; no synthetic map is drawn here."""
    frame = Image.new('RGB', (1600, 800), '#131b26')
    draw = ImageDraw.Draw(frame)
    title, small = fonts()
    draw.text((20, 12), f'GAZEBO  ·  {scenario}', font=title, fill='#f3f6fa')
    draw.text((820, 12), 'ROS / RViz  ·  карта из лидара', font=title, fill='#f3f6fa')
    # Remove application menus while retaining each entire render viewport.
    gazebo_view = gazebo.crop((0, 48, gazebo.width, gazebo.height-40))
    # With Panels=[] the render viewport fills the window between the toolbar,
    # status bar and two 16-pixel dock buttons.
    rviz_view = rviz.crop((16, 59, rviz.width-16, rviz.height-27))
    for offset, view in ((0, gazebo_view), (800, rviz_view)):
        fitted = ImageOps.contain(view, (800, 690), Image.Resampling.BILINEAR)
        frame.paste(fitted, (offset + (800-fitted.width)//2, 48 + (690-fitted.height)//2))
    draw.line((800, 0, 800, 800), fill='#64748b', width=2)
    sim_time = state.get('sim_time_s', 0.)
    draw.text((20, 753), f'Время симуляции: {sim_time:.1f} с', font=small, fill='#d1d9e6')
    speed = float(os.environ.get('VISUALIZATION_SPEED', '2'))
    planner = 'UPath' if os.environ.get('VISUALIZATION_PLANNER', 'UPath') == 'UPath' else 'Nav2 / NavFn (Dijkstra)'
    draw.text((20, 776), f'TurtleBot3 Waffle · {planner} · воспроизведение ×{speed:g}',
              font=small, fill='#d1d9e6')
    draw.text((820, 753), 'Голубой: лидар   Зелёный: путь   Оранжевый: траектория',
              font=small, fill='#d1d9e6')
    draw.text((820, 776), 'Тёмное: неизвестно · Серое: изучено · Цветное: стоимости',
              font=small, fill='#d1d9e6')
    return frame


class VideoWriter:
    def __init__(self, path, fps, size, log):
        self.path = path
        self.temporary = path.with_name(path.stem + '.tmp.mp4')
        self.process = subprocess.Popen([
            'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-video_size', f'{size[0]}x{size[1]}',
            '-framerate', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
            '-preset', 'ultrafast', '-crf', '18', '-threads', '2',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(self.temporary)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)

    def write(self, data):
        self.process.stdin.write(data)

    def finish(self):
        self.process.stdin.close()
        if self.process.wait(timeout=120):
            raise RuntimeError('Video encoding failed; inspect capture_ffmpeg.log')
        os.replace(self.temporary, self.path)

    def abort(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def playback_indices(records, fps, speed):
    """Resample actual captured frames on simulation time, retaining real pauses."""
    times = []
    for entry in records:
        times.append(max(times[-1] if times else 0., entry['clock_time_s']))
    count = max(1, math.ceil((times[-1]-times[0])*fps/speed) + 1)
    indices = [max(0, bisect_right(times, times[0]+i*speed/fps)-1) for i in range(count)]
    # Show the final observation, then hold the reached-goal frame for one second.
    indices[-1] = len(records)-1
    return indices + [len(records)-1]*fps


def keep_intermediates():
    return os.environ.get('VISUALIZATION_KEEP_INTERMEDIATES', 'false').lower() in ('true', '1')


def cleanup_capture(out, split):
    """Remove encoding inputs only after both primary outputs are complete."""
    if keep_intermediates():
        return
    name = 'gazebo_ros' if split else 'gazebo'
    if not all((out/(name+suffix)).is_file() for suffix in ('.gif', '.mp4')):
        raise RuntimeError('Cannot clean capture without completed GIF and MP4')
    names = ['capture.mp4', 'palette.png', 'first_frame.png']
    if split:
        names.extend(['gazebo.gif', 'gazebo.png'])
    for filename in names:
        (out/filename).unlink(missing_ok=True)


def render_playback(out, records, fps, speed, size, split, log):
    indices = playback_indices(records, fps, speed)
    name = 'gazebo_ros' if split else 'gazebo'
    writer = VideoWriter(out/(name+'.mp4'), fps, size, log)
    decoder = subprocess.Popen([
        'ffmpeg', '-hide_banner', '-loglevel', 'error', '-threads', '1',
        '-i', str(out/'capture.mp4'), '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-threads', '1', 'pipe:1'], stdout=subprocess.PIPE, stderr=log)
    frame_bytes = size[0]*size[1]*3
    cursor = 0
    try:
        for source_index in range(len(records)):
            data = decoder.stdout.read(frame_bytes)
            if len(data) != frame_bytes:
                raise RuntimeError(f'Incomplete source video at frame {source_index}')
            while cursor < len(indices) and indices[cursor] == source_index:
                writer.write(data)
                cursor += 1
        if cursor != len(indices):
            raise RuntimeError('Playback frame mapping incomplete')
        decoder.stdout.close()
        if decoder.wait(timeout=120):
            raise RuntimeError('Source video decoding failed')
        writer.finish()
    finally:
        writer.abort()
        if decoder.poll() is None:
            decoder.terminate()
            decoder.wait(timeout=10)

    def ffmpeg(arguments):
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                        '-threads', '1', '-filter_threads', '1',
                        '-filter_complex_threads', '1', *arguments],
                       stdout=subprocess.DEVNULL, stderr=log, check=True, timeout=300)

    video = str(out/(name+'.mp4'))
    palette = str(out/'palette.png')
    ffmpeg(['-i', video, '-vf', 'palettegen=stats_mode=diff', '-frames:v', '1', palette])
    temporary = out/(name+'.tmp.gif')
    ffmpeg(['-i', video, '-i', palette, '-lavfi',
            'paletteuse=dither=none:diff_mode=rectangle', '-loop', '0', str(temporary)])
    os.replace(temporary, out/(name+'.gif'))
    if split and keep_intermediates():
        temporary = out/'gazebo.tmp.gif'
        ffmpeg(['-i', video, '-i', palette, '-filter_complex',
                '[0:v]crop=800:800:0:0[v];[v][1:v]paletteuse=dither=none:diff_mode=rectangle',
                '-loop', '0', str(temporary)])
        os.replace(temporary, out/'gazebo.gif')
    return indices


def record():
    import rclpy
    from rclpy.executors import SingleThreadedExecutor, ExternalShutdownException
    from rclpy.parameter import Parameter
    capture_fps = float(os.environ.get('VISUALIZATION_CAPTURE_FPS', '12'))
    output_fps = int(os.environ.get('VISUALIZATION_GIF_FPS', '20'))
    speed = float(os.environ.get('VISUALIZATION_SPEED', '2'))
    if not 1 <= capture_fps <= 60 or not 1 <= output_fps <= 50 or not .1 <= speed <= 20:
        raise ValueError('Invalid capture FPS, GIF FPS or playback speed')
    rclpy.init()
    node = rclpy.create_node('visualization_capture')
    node.set_parameters([Parameter('use_sim_time', value=True)])
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin():
        try:
            executor.spin()
        except ExternalShutdownException:
            pass

    thread = threading.Thread(target=spin, daemon=True)
    thread.start()
    out = Path(os.environ['RUN_DIR'])
    split = os.environ.get('VISUALIZATION_MODE', 'split') == 'split'
    scenario = json.loads((out/'scenario.json').read_text())['scenario']
    size = (1600, 800) if split else (960, 675)
    records = []
    writer = None
    deadline = time.monotonic() + 720
    next_frame = time.monotonic()
    preview_time = 0.
    try:
        with (out/'capture_frames.jsonl').open('w') as manifest, \
             (out/'capture_ffmpeg.log').open('w') as log:
            while time.monotonic() < deadline:
                before = time.monotonic()
                if not (out/'ready.json').exists():
                    time.sleep(.1)
                    next_frame = time.monotonic()
                    continue
                gazebo = screenshot()
                after_gazebo = time.monotonic()
                rviz = screenshot('rviz') if split else None
                after_rviz = time.monotonic()
                if gazebo is None or (split and rviz is None):
                    time.sleep(.1)
                    continue
                clock = node.get_clock().now().nanoseconds/1e9
                state = json.loads((out/'ros_view_state.json').read_text()) if split else {}
                # Label and resampling use the capture clock; scan timestamps and
                # observation counts remain separately recorded in ros_state.
                frame = paired_frame(gazebo, rviz, scenario, {**state, 'sim_time_s': clock}) if split \
                    else ImageOps.pad(gazebo, size, color='#131b26')
                if writer is None:
                    writer = VideoWriter(out/'capture.mp4', capture_fps, size, log)
                writer.write(frame.tobytes())
                entry = {'index': len(records), 'monotonic_s': before,
                         'wall_time_s': time.time(), 'clock_time_s': clock,
                         'gazebo_capture_s': after_gazebo-before,
                         'pair_capture_s': after_rviz-before, 'ros_state': state}
                records.append(entry)
                manifest.write(json.dumps(entry)+'\n')
                manifest.flush()
                finished = (out/'result.json').exists()
                if before-preview_time >= 5 or finished:
                    atomic_image(gazebo, out/'gazebo.png')
                    if split:
                        atomic_image(frame, out/'gazebo_ros.png')
                    preview_time = before
                if not (out/'capture_ready.json').exists():
                    (out/'capture_ready.json').write_text(json.dumps(entry))
                if finished:
                    break
                # Target intervals include capture/encoding cost instead of
                # adding a fixed sleep to it. Skip missed deadlines, not frames.
                next_frame += 1/capture_fps
                now = time.monotonic()
                if next_frame < now:
                    next_frame = now
                time.sleep(max(0, next_frame-now))
            else:
                raise TimeoutError('Recording did not complete before timeout')
            if not records:
                raise RuntimeError('No application frames captured')
            writer.finish()
            indices = render_playback(out, records, output_fps, speed, size, split, log)
        cleanup_capture(out, split)
        elapsed = records[-1]['monotonic_s']-records[0]['monotonic_s']
        summary = {'mode': 'split' if split else 'gazebo', 'source_frames': len(records),
                   'frames': len(indices), 'gif_fps': output_fps,
                   'capture_target_fps': capture_fps,
                   'capture_achieved_fps': (len(records)-1)/elapsed if elapsed else 0,
                   'playback_speed_sim': speed, 'duration_ms': round(len(indices)*1000/output_fps),
                   'unique_source_frames_used': len(set(indices)),
                   'max_pair_capture_s': max(e['pair_capture_s'] for e in records),
                   'first_sim_time_s': records[0]['clock_time_s'],
                   'last_sim_time_s': records[-1]['clock_time_s'],
                   'source_capture_retained': keep_intermediates()}
        (out/'capture_done.json').write_text(json.dumps(summary, indent=2))
    finally:
        if writer is not None:
            writer.abort()
        executor.shutdown(timeout_sec=2)
        thread.join(timeout=2)
        node.destroy_node()
        rclpy.try_shutdown()
        if x11_connection.cache_info().currsize:
            lib, display = x11_connection()
            lib.XCloseDisplay(display)
            x11_connection.cache_clear()
            window_cache.clear()


if __name__ == '__main__':
    try:
        record()
    except Exception as exc:
        (Path(os.environ['RUN_DIR'])/'capture_failure.json').write_text(json.dumps({'error': str(exc)}))
        raise
