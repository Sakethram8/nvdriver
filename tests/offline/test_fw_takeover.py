"""Compile the firmware-takeover ownership helpers against a synthetic register file.

After a firmware-lit boot (VBIOS/GOP), kms_release_firmware_heads() detaches only the
SORs and windows the firmware heads own. These helpers pick them from the Core
channel's SOR_SET_CONTROL owner mask and WINDOW_SET_CONTROL owner.
"""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
_VM_TESTS = str(ROOT / "tests/vm")
if _VM_TESTS not in sys.path:
    sys.path.insert(0, _VM_TESTS)
from cc_helper import cc_cmd, run_probe  # noqa: E402

SOURCE = ROOT / 'kernel-open/nvidia-modeset/nvidia_rs_modeset.c'


def helper(text, signature):
    """The definition of `signature`: a prototype ends in ';' before any '{'."""
    a = 0
    while True:
        a = text.index('static ' + signature + '(', a)
        if text.index('{', a) < text.index(';', a):
            return text[a:text.index('\n}', a) + 2]
        a += 1


class FirmwareTakeoverTests(unittest.TestCase):
    def test_owned_sors_and_windows(self):
        text = SOURCE.read_text()
        functions = '\n'.join(helper(text, sig) for sig in (
            'u32 kms_fw_owned_sors',
            'u32 kms_fw_owned_windows',
        ))
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'test'
            subprocess.run([*cc_cmd(), '-std=gnu11', '-Wall', '-Werror',
                            '-x', 'c', '-', '-o', str(exe)], check=True, text=True,
                           input=FIXTURE.replace('HELPERS', functions))
            run_probe(exe, 'fw_takeover')

    def test_takeover_is_wired(self):
        """The release runs before the head quiesce, and the CA7D handover keeps its own path."""
        text = SOURCE.read_text()
        commit = text[text.index('static int kms_hw_commit_head('):]
        release = commit.index('kms_release_firmware_heads(dev)')
        quiesce = commit.index('kms_hw_quiesce_heads_for_enable(dev, head, commit->dpy_id)')
        self.assertLess(release, quiesce)
        capture = helper(text, 'void kms_capture_firmware_heads')
        self.assertIn('dev->ca_boot_dpy', capture)
        self.assertIn('0xca7dU', capture)
        self.assertIn('core_channel_class < 0xc37dU', capture)
        self.assertIn('fw_takeover', capture)


FIXTURE = r"""
#include <assert.h>
#include <stdint.h>
typedef uint32_t u32;
#define BIT(n) (1U << (n))
#define __iomem
#define readl(p) (*(const volatile u32 *)(p))
#define NVDISP_CORE_SOR_SET_CTRL_BASE 0x300
#define NVDISP_CORE_WIN_SET_CTRL_BASE 0x1000
HELPERS
static u32 r[0x2000 / 4];
static void set(u32 off, u32 v) { r[off / 4] = v; }
int main(void)
{
    const char *core = (const char *)r;
    u32 s, w;

    /* Idle engine: SORs owned by no head (protocol bits only), windows owner NONE. */
    for (s = 0; s < 8; s++)
        set(0x300 + s * 0x20, 0x100);
    for (w = 0; w < 32; w++)
        set(0x1000 + w * 0x80, 0xf);
    assert(kms_fw_owned_sors(core, 0x1, 4) == 0);
    assert(kms_fw_owned_windows(core, 0x1, 8) == 0);

    /* GA104 after the GOP: head 0 drives SOR1 as DP_B (0x901), window 0 on head 0. */
    set(0x300 + 1 * 0x20, 0x901);
    set(0x1000 + 0 * 0x80, 0x0);
    assert(kms_fw_owned_sors(core, 0x1, 4) == BIT(1));
    assert(kms_fw_owned_windows(core, 0x1, 8) == BIT(0));
    /* Another head's resources are not touched. */
    assert(kms_fw_owned_sors(core, 0x2, 4) == 0);
    assert(kms_fw_owned_windows(core, 0x2, 8) == 0);

    /* Two firmware heads; head 1 drives SOR3 and windows 2 and 3. */
    set(0x300 + 3 * 0x20, 0x802);
    set(0x1000 + 2 * 0x80, 0x1);
    set(0x1000 + 3 * 0x80, 0x1);
    assert(kms_fw_owned_sors(core, 0x3, 4) == (BIT(1) | BIT(3)));
    assert(kms_fw_owned_windows(core, 0x3, 8) == (BIT(0) | BIT(2) | BIT(3)));

    /* The counts bound the scan: SOR3 and windows 2..3 are past them. */
    assert(kms_fw_owned_sors(core, 0x3, 2) == BIT(1));
    assert(kms_fw_owned_windows(core, 0x3, 2) == BIT(0));
    return 0;
}
"""


if __name__ == '__main__':
    unittest.main()
