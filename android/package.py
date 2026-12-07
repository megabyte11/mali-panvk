#!/usr/bin/env python3
"""Package a stripped driver as an adrenotools-style zip: meta.json, libvulkan_panfrost.so and
the third-party notices (NOTICE.txt).

usage: package.py <stripped libvulkan_panfrost.so> <output dir>
"""
import json
import os
import re
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git(*args):
    try:
        run = lambda *a: subprocess.run(['git', '-C', ROOT, *a], capture_output=True, text=True,
                                        check=True).stdout.strip()
        # Only this repository's history, never an enclosing one.
        if os.path.normcase(os.path.abspath(run('rev-parse', '--show-toplevel'))) != os.path.normcase(ROOT):
            return ''
        return run(*args)
    except (OSError, subprocess.CalledProcessError):
        return ''


def unstripped_sections(path):
    """Names of symbol-table and debug sections left in an ELF64 little-endian file."""
    data = open(path, 'rb').read()
    if data[:4] != b'\x7fELF' or data[4] != 2 or data[5] != 1:
        sys.exit('error: %s is not a 64-bit little-endian ELF file' % path)
    shoff = int.from_bytes(data[0x28:0x30], 'little')
    shentsize = int.from_bytes(data[0x3a:0x3c], 'little')
    shnum = int.from_bytes(data[0x3c:0x3e], 'little')
    shstrndx = int.from_bytes(data[0x3e:0x40], 'little')
    sections = [data[shoff + i * shentsize:shoff + (i + 1) * shentsize] for i in range(shnum)]
    strtab = sections[shstrndx]
    str_off = int.from_bytes(strtab[0x18:0x20], 'little')
    names = []
    for s in sections:
        name_off = str_off + int.from_bytes(s[0:4], 'little')
        names.append(data[name_off:data.index(b'\0', name_off)].decode('ascii', 'replace'))
    return [n for n in names if n == '.symtab' or n.startswith('.debug')]


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    lib, out_dir = sys.argv[1], sys.argv[2]

    leftovers = unstripped_sections(lib)
    if leftovers:
        sys.exit('error: %s is not stripped (%s); run llvm-strip first' % (lib, ', '.join(leftovers[:4])))

    mesa_version = open(os.path.join(ROOT, 'VERSION')).read().strip()
    header = open(os.path.join(ROOT, 'include', 'vulkan', 'vulkan_core.h')).read()
    api = re.search(r'VK_HEADER_VERSION_COMPLETE VK_MAKE_API_VERSION\(0, (\d+), (\d+), VK_HEADER_VERSION\)', header)
    patch = re.search(r'#define VK_HEADER_VERSION (\d+)', header)
    # The headers say 1.4; PanVK reports 1.4 on Valhall and most Bifrost GPUs, but 1.3 on
    # Bifrost GPUs with fewer than 8 colour attachments (G71). The package states what every
    # supported GPU gets.
    vulkan = 'Vulkan 1.3.%s' % patch.group(1)

    commit = git('rev-parse', '--short', 'HEAD')
    count = git('rev-list', '--count', 'HEAD') or '1'
    branch = os.environ.get('PANVK_CHANNEL') or git('rev-parse', '--abbrev-ref', 'HEAD')
    is_beta = branch == 'beta'
    suffix = '-' + commit if commit else ''

    if is_beta:
        pkg_name = 'PanVK Mali-G720 POCO X7 Pro BETA (Mesa %s%s)' % (mesa_version, suffix)
        zip_tag = 'g720beta'
        desc = (
            'Unofficial AI-assisted BETA test build based on JimVulkan/mali-panvk '
            '(Mesa %s) for POCO X7 Pro (Dimensity 8400-Ultra / 8x Cortex-A725 / '
            'Mali-G720 MC7, arch v12, coherency=0): full CSF pipeline overhaul '
            '(deduped barrier FLUSH_CACHE2, removed duplicate end-of-cmdbuf L2 clean, '
            'true idle-subqueue skipping with seqno catch-up, VS/FS desc dirty fix, '
            'zero-malloc submit, async AcquireImageANDROID + direct poll sync wait, '
            'kbase anchor mmap reuse, zstd disk shader cache, lazy NIR precomp skip '
            'on cache hits, Valhall SSBO 128-bit vectorization, Cortex-A725 codegen). '
            'Personal testing build — all credit to JimVulkan and Mesa/PanVK.' % mesa_version
        )
    else:
        pkg_name = 'PanVK Mali-G720 POCO X7 Pro Fix (Mesa %s%s)' % (mesa_version, suffix)
        zip_tag = 'g720fix'
        desc = (
            'Unofficial AI-assisted personal test build based on JimVulkan/mali-panvk '
            '(Mesa %s) for POCO X7 Pro (Dimensity 8400-Ultra / 8x Cortex-A725 / '
            'Mali-G720 MC7, arch v12, coherency=0): inner-shareable MEM_IMPORT '
            '(0x4080f) fixing exception 0x88, lazy KCPU fences, idle-subqueue '
            'flush/kick skipping, deduplicated CSF L2 flushes, eventfd instant '
            'wakeup, stack submit calls, verified disk shader cache, and '
            'Cortex-A725 (-mcpu=cortex-a725+nosve) codegen. Personal troubleshooting '
            'build only — all credit to JimVulkan and Mesa/PanVK.' % mesa_version
        )

    meta = {
        'schemaVersion': 1,
        # Launchers (Winlator, Bannerlator) install a driver into a directory named after this:
        # no path separators, or the install is left behind as "tmp".
        'name': pkg_name,
        'description': desc,
        'author': 'JimVulkan (personal AI-assisted patch by megabyte11)',
        'packageVersion': count,
        'vendor': 'Mesa',
        'driverVersion': vulkan,
        'minApi': 31,
        'libraryName': 'libvulkan_panfrost.so',
    }

    os.makedirs(out_dir, exist_ok=True)
    zip_path = os.path.join(out_dir, 'mali-panvk-%s-%s%s.zip' % (mesa_version, zip_tag, suffix))
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('meta.json', json.dumps(meta, indent=2) + '\n')
        z.write(lib, 'libvulkan_panfrost.so')
        z.write(os.path.join(ROOT, 'android', 'NOTICE.txt'), 'NOTICE.txt')
    print('packaged %s (%s, %.1f MB)' % (zip_path, vulkan, os.path.getsize(zip_path) / 1e6))


if __name__ == '__main__':
    main()
