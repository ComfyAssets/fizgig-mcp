"""What Fizgig changes under fizgig_detail_crops/ beyond the files a plan names.

Upstream facts (Fizgig 56dfb585, dataset/detail_crops.py): crops live in
fizgig_detail_crops/<size>mp/ (size_name). make(), which Image Prep's Detail Crops runs for every
size up to the chosen one, deletes a crop's caption when its crop box moves (the picture, its mask
or the rule changed) and deletes the crop, mask crop and caption of a picture that left the
folder or is smaller than the size. share_captions() copies each crop's caption from the largest
size that has one over the same crop at every other size, whether crops are switched on or not;
Detail Crops runs it, and so do caption find/replace and add-text on apply (web/captions.py
_mirror_crops). So the captions and manifests there are backed up before those writes and
checked after them; crop pictures and mask crops are only counted, since Detail Crops cuts them
again.
"""

from pathlib import Path

from .datasets import LIMIT_ENTRIES, MASK_EXTS, PICTURE_EXTS, file_sha
from .jobs import check
from .review_files import is_link

CROPS_DIR = "fizgig_detail_crops"  # dataset/detail_crops.py DIR


def crop_root(folder):
    """The crop folder, or None when there is none. A link is refused: Fizgig writes through it."""
    root = folder / CROPS_DIR
    check(
        not is_link(root),
        "fizgig_detail_crops is a link. Fix it in the folder first.",
    )
    return root if root.is_dir() else None


IMAGE_EXTS = PICTURE_EXTS | set(MASK_EXTS)


def crop_files(folder, ext=""):
    """Paths (relative to folder) of the regular files under fizgig_detail_crops/ ending in ext,
    in any case: a disk that ignores case lets Fizgig write over those too.

    A link anywhere in the tree is refused, whatever its name: Fizgig writes captions into
    every size folder and beside every crop picture, so it would write through it."""
    root = crop_root(folder)
    if root is None:
        return []
    found = []
    for scanned, p in enumerate(root.rglob("*"), 1):
        check(
            scanned <= LIMIT_ENTRIES,
            "fizgig_detail_crops holds too many files to back up.",
        )
        check(
            not is_link(p),
            "A file or folder under fizgig_detail_crops is a link. Fizgig would write "
            "through it; fix it in the folder first.",
        )
        if p.name.casefold().endswith(ext.casefold()) and p.is_file():
            found.append(str(p.relative_to(folder)))
    return sorted(found)


def crop_text_files(folder):
    """The crop files that cannot be regenerated: captions and manifests, not pictures or masks.

    Crop pictures and mask crops are cut again from the pictures by the next Detail Crops."""
    return [
        rel for rel in crop_files(folder) if Path(rel).suffix.lower() not in IMAGE_EXTS
    ]


def size_of(name):
    """A size folder's megapixels as upstream's sizes() reads them, 0 when it is not one."""
    if not name.endswith("mp"):
        return 0.0
    try:
        return float(name[:-2])
    except ValueError:
        return 0.0


def size_dirs(folder):
    """The crop size folders (relative to folder), largest first."""
    root = crop_root(folder)
    if root is None:
        return []
    dirs = [d for d in root.iterdir() if d.is_dir() and size_of(d.name) > 0]
    return [
        str(d.relative_to(folder))
        for d in sorted(dirs, key=lambda d: size_of(d.name), reverse=True)
    ]


def crop_changes(folder, ext, before, planned):
    """Counts of crop captions changed since before ({relative path: sha}).

    planned: caption names in the largest size that the dry run listed. mirrored: a caption
    that now holds the bytes of the same crop's caption at the largest size that has one, as
    share_captions writes. other: any other change, a removal included."""
    dirs = size_dirs(folder)
    now = {
        rel: file_sha(folder / rel)
        for rel in set(before) | set(crop_files(folder, ext))
    }
    counts = dict(planned=0, mirrored=0, other=0)
    for rel, sha in now.items():
        if before.get(rel) == sha:
            continue
        parent, name = str(Path(rel).parent), Path(rel).name
        source = next(
            (str(Path(d) / name) for d in dirs if (folder / d / name).is_file()), None
        )
        if dirs and parent == dirs[0] and name in planned and sha is not None:
            counts["planned"] += 1
        elif sha and source not in (None, rel) and now.get(source) == sha:
            counts["mirrored"] += 1
        else:
            counts["other"] += 1
    return counts
