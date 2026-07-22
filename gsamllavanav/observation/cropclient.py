"""
An rgbd image client that uses cropped raster image.

Examples
--------
>>> cropclient.load_image_cache()
>>> rgb, depth = cropclient.crop_view_area('birmingham_block_0', Pose4D(350, 243, 30, np.pi/4), (500, 500))
"""
import gc
from typing import Literal

import cv2
import numpy as np
import math
import rasterio
import rasterio.mask
from copy import deepcopy
from tqdm import tqdm

from gsamllavanav.mapdata import GROUND_LEVEL
from gsamllavanav.defaultpaths import ORTHO_IMAGE_DIR
from gsamllavanav.space import Pose4D, view_area_corners


# module-wise image cache
_raster_cache = None
_rgb_cache = None
_height_cache = None  # can be converted to depth


def get_rgbd(map_name: str, pose: Pose4D, rgb_size: tuple[int, int], depth_size: tuple[int, int]):

    rgb = crop_image(map_name, pose, rgb_size, 'rgb')
    depth = crop_image(map_name, pose, depth_size, 'depth')

    return rgb, depth

def _crop_image_from_center(image, center_x, center_y, target_width, target_height):
    """
    Crop a fixed-size image centered on the given point.
    Args:
        image: input image
        center_x, center_y: center point coordinates
        target_width, target_height: target size
    """
    # get the original image size
    h, w = image.shape[:2]

    # compute the crop region
    x1 = int(center_x - target_width // 2)
    y1 = int(center_y - target_height // 2)
    x2 = x1 + target_width
    y2 = y1 + target_height

    # create the padded image
    padded = np.zeros((target_height, target_width, image.shape[2]) if len(image.shape) == 3 else (target_height, target_width), dtype=image.dtype)

    # compute the actual crop and padding regions
    src_x1 = max(0, x1)
    src_y1 = max(0, y1)
    src_x2 = min(w, x2)
    src_y2 = min(h, y2)

    dst_x1 = max(0, -x1)
    dst_y1 = max(0, -y1)
    dst_x2 = target_width - max(0, x2 - w)
    dst_y2 = target_height - max(0, y2 - h)

    # copy the valid region
    padded[dst_y1:dst_y2, dst_x1:dst_x2] = image[src_y1:src_y2, src_x1:src_x2]

    return padded


def _get_px_list(map_name: str, pose_list: list) -> list[tuple[int, int]]:
    return [_get_pose_px(map_name, pose) for pose in pose_list]

def _get_pose_px(map_name: str, pose: Pose4D) -> tuple[int, int]:
    # view_area_corners_rowcol = _compute_view_area_corners_rowcol(map_name, pose)
    # # compute the center point (mean)
    # center = np.mean(view_area_corners_rowcol, axis=0)

    # # convert to integer coordinates
    # center_x, center_y = int(center[1]), int(center[0])  # row,col -> x,y
    # return [center_x, center_y]
    raster = _raster_cache[map_name]

    center_x, center_y = raster.index(pose.x, pose.y)
    return center_y, center_x

def draw_triangle(img, center, direction, size=10, color=(0, 0, 255), thickness=2):
    """
    Draw a triangular marker pointing toward the next point.
    :param img: image
    :param center: center point of the triangle (x, y)
    :param direction: direction vector of the triangle (dx, dy)
    :param size: triangle size
    :param color: triangle color
    :param thickness: border thickness
    """
    # normalize the direction vector
    dx, dy = direction
    length = math.sqrt(dx ** 2 + dy ** 2)
    if length == 0:  # avoid zero vector
        return
    dx /= length
    dy /= length

    # compute the three vertices of the triangle
    tip = (int(center[0] + dx * size), int(center[1] + dy * size))  # tip
    left = (int(center[0] - dy * size / 2), int(center[1] + dx * size / 2))  # left point
    right = (int(center[0] + dy * size / 2), int(center[1] - dx * size / 2))  # right point

    # draw the triangle
    points = np.array([tip, left, right], np.int32)
    cv2.polylines(img, [points], isClosed=True, color=color, thickness=thickness)
    cv2.fillPoly(img, [points], color=color)  # fill the triangle


def crop_image(map_name: str, pose: Pose4D, shape: tuple[int, int], type: Literal['rgb', 'depth', 'trajectory'], trajectory=None, px_arrays=None, landmark_names=None) -> np.ndarray:
    if type == 'trajectory':
        # assume cropclient._rgb_cache[eps.map_name] is the original RGB image
        image = deepcopy(_rgb_cache[map_name])

        # merge the RGB image with an alpha channel to form an RGBA image
        image = np.dstack((image, np.ones((image.shape[0], image.shape[1]), dtype=np.uint8) * 255))  # BGRA format
        for px_array, landmark_name in zip(px_arrays, landmark_names):
            # create a new temporary image for drawing the filled polygon
            overlay = np.zeros_like(image)

            # fill the polygon (semi-transparent, BGRA)
            cv2.fillPoly(overlay, px_array, color=(0, 255, 255, 80))  # use BGRA format (BGR + Alpha)

            # extract the alpha channel
            alpha = overlay[:, :, 3] / 255.0  # normalize the alpha channel to [0, 1]
            alpha_inv = 1.0 - alpha

            # composite the overlay onto the original image
            for c in range(3):  # composite over the BGR channels (first three channels)
                image[:, :, c] = (alpha_inv * image[:, :, c] + alpha * overlay[:, :, c]).astype(np.uint8)


            # Calculate centroid using mean of all points
            centroid_x = int(np.mean(px_array[0][:, 0]))
            centroid_y = int(np.mean(px_array[0][:, 1]))

            # Add text annotation at the centroid
            cv2.putText(image, landmark_name,
                        (centroid_x, centroid_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (255, 0, 0, 255), 2)
        p = []
        for t in trajectory:
            p.append(_get_pose_px(map_name, t))
        # Draw the trajectory line with stars
        for i in range(len(p)-1):
            cv2.line(image, p[i], p[i+1], (255, 0, 0, 255), 10)  # Draw line segments
            # compute the direction vector
            direction = (p[i + 1][0] - p[i][0], p[i + 1][1] - p[i][1])
            # draw the triangular direction marker
            draw_triangle(image, p[i], direction, size=10, color=(255, 255, 255, 255))
            # cv2.drawMarker(image, p[i], (0, 0, 255), cv2.MARKER_STAR, 10, 2)  # Draw stars at points
        cv2.drawMarker(image, p[-1], (0, 255, 0, 255), cv2.MARKER_STAR, 10, 2)  # Draw star at last point
        cv2.drawMarker(image, p[0], (255, 255, 0, 255), cv2.MARKER_STAR, 10, 2)  # Draw star at last point
        return image # _crop_image_from_center(image, p[-1][0], p[-1][1], shape[0], shape[1])

    image = (_rgb_cache if type =='rgb' else _height_cache)[map_name]
    # compute the four corners - crop - perspective transform - resize to the target size
    view_area_corners_rowcol = _compute_view_area_corners_rowcol(map_name, pose)  # compute the four corners of the view area
    view_area_corners_colrow = np.flip(view_area_corners_rowcol, axis=-1)

    img_row, img_col = shape
    img_corners_colrow = [(0, 0), (img_col-1, 0), (img_col - 1, img_row - 1), (0, img_row - 1)]
    img_corners_colrow = np.array(img_corners_colrow, dtype=np.float32)
    img_transform = cv2.getPerspectiveTransform(view_area_corners_colrow, img_corners_colrow)
    cropped_image = cv2.warpPerspective(image, img_transform, shape)

    if type == 'depth':
        cropped_image = pose.z - cropped_image
        cropped_image = cropped_image[..., np.newaxis]

    return cropped_image


def _compute_view_area_corners_rowcol(map_name: str, pose: Pose4D):
    """Returns the [front-left, front-right, back-right, back-left] corners of
    the view area in (row, col) order
    """

    raster = _raster_cache[map_name]

    view_area_corners_rowcol = [raster.index(x, y) for x, y in view_area_corners(pose, GROUND_LEVEL[map_name])]

    return np.array(view_area_corners_rowcol, dtype=np.float32)


def load_image_cache(image_dir=ORTHO_IMAGE_DIR, alt_env: Literal['', 'flood', 'ground_fissure'] = ''):
    if alt_env:
        image_dir = image_dir/alt_env

    global _raster_cache, _rgb_cache, _height_cache

    if _raster_cache is None:
        _raster_cache = {
            raster_path.stem: rasterio.open(raster_path)
            for raster_path in image_dir.glob("*.tif")
        }

    if _rgb_cache is None:
        _rgb_cache = {
            rgb_path.stem: cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)
            for rgb_path in tqdm(list(image_dir.glob("*.png")), desc="reading rgb data from disk", leave=False)
        }

    if _height_cache is None:
        _height_cache = {
            map_name: raster.read(1)  # read first channel (1-based index)
            for map_name, raster in tqdm(_raster_cache.items(), desc="reading depth data from disk", leave=False)
        }



def clear_image_cache():
    global _raster_cache, _rgb_cache, _height_cache

    if _raster_cache is not None:
        for dataset in _raster_cache:
            dataset.close()

    _raster_cache = _rgb_cache = _height_cache = None
    gc.collect()
