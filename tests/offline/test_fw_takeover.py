"""Compile the firmware-takeover ownership helpers against a synthetic register file.

After a firmware-lit boot (VBIOS/GOP), kms_release_firmware_heads() detaches only the
SORs and windows the firmware heads own. These helpers pick them from the Core
channel's SOR_SET_CONTROL owner mask and WINDOW_SET_CONTROL owner. A head whose
capture query failed is asked again, and a sink that refused its wake stays pending.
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
        release = commit.index('kms_release_firmware_heads(dev, commit->dpy_id)')
        quiesce = commit.index('kms_hw_quiesce_heads_for_enable(dev, head, commit->dpy_id)')
        self.assertLess(release, quiesce)
        capture = helper(text, 'void kms_capture_firmware_heads')
        self.assertIn('dev->ca_boot_dpy', capture)
        self.assertIn('0xca7dU', capture)
        self.assertIn('core_channel_class < 0xc37dU', capture)
        self.assertIn('fw_takeover', capture)
        self.assertIn('fw_query_failed_heads |= BIT(h)', capture)

    def test_dp_handover_locking_and_uhbr(self):
        """The AUX lock spans D3 to the wake, and an UHBR-capable device keeps automatic DP."""
        release = helper(SOURCE.read_text(), 'int kms_release_firmware_heads')
        lock = release.index('mutex_lock(kms_dp_aux_mutex(dev, dpy))')
        d3 = release.index('kms_dp_aux_transfer_gsp(dev, dpy, 0x600, &d3, 1, true)')
        wake = release.index('kms_dp_sink_wake(dev, dpy)')
        unlock = release.index('mutex_unlock(kms_dp_aux_mutex(dev, dpy))')
        self.assertLess(lock, d3)
        self.assertLess(d3, wake)
        self.assertLess(wake, unlock)
        self.assertIn('fw_wake_pending_dpys |= dpy', release[wake:unlock])
        self.assertLess(release.index('dev->dp_uhbr_capable'),
                        release.index('kms_enable_dp_manual_mode_gsp(dev)'))
        self.assertLess(release.index('kms_retry_firmware_head_queries(dev, core, max_sors)'),
                        release.index('heads = dev->fw_heads'))
        self.assertIn('return kms_wake_firmware_sinks(dev, commit_dpy);\n}', release[-80:])

    def test_failed_queries_and_wakes_are_retried(self):
        text = SOURCE.read_text()
        functions = '\n'.join(helper(text, sig) for sig in (
            'u32 kms_fw_owned_sors',
            'void kms_retry_firmware_head_queries',
            'int kms_wake_firmware_sinks',
        ))
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'test'
            subprocess.run([*cc_cmd(), '-std=gnu11', '-Wall', '-Werror',
                            '-x', 'c', '-', '-o', str(exe)], check=True, text=True,
                           input=RETRY_FIXTURE.replace('HELPERS', functions))
            run_probe(exe, 'fw_takeover_retry')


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

RETRY_FIXTURE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
typedef uint32_t u32;
#define BIT(n) (1U << (n))
#define __iomem
#define EIO 5
#define readl(p) (*(const volatile u32 *)(p))
#define NVDISP_CORE_SOR_SET_CTRL_BASE 0x300
#define NV_RS_KMS_MAX_HEADS 4
#define pr_warn(...) ((void)0)
#define pr_warn_ratelimited(...) ((void)0)
struct mutex { int held; };
struct nv_rs_kms_device {
    u32 fw_heads, fw_dpys, fw_query_failed_heads, fw_wake_pending_dpys;
    struct mutex dp_aux_lock[32];
};
static struct mutex *kms_dp_aux_mutex(struct nv_rs_kms_device *dev, u32 dpy)
{
    return &dev->dp_aux_lock[__builtin_ctz(dpy)];
}
static void mutex_lock(struct mutex *m) { assert(!m->held); m->held = 1; }
static void mutex_unlock(struct mutex *m) { assert(m->held); m->held = 0; }
/* What RM answers per head: -1 no answer, else the displayId the firmware drives. */
static int answer[NV_RS_KMS_MAX_HEADS];
static bool kms_query_firmware_head(struct nv_rs_kms_device *dev, u32 head, u32 *dpy)
{
    (void)dev;
    if (answer[head] < 0)
        return false;
    *dpy = (u32)answer[head];
    return true;
}
static u32 refuse_wake, wakes;
static bool kms_dp_sink_wake(struct nv_rs_kms_device *dev, u32 dpy)
{
    assert(kms_dp_aux_mutex(dev, dpy)->held);
    wakes++;
    return !(refuse_wake & dpy);
}
HELPERS
static u32 r[0x800 / 4];
int main(void)
{
    struct nv_rs_kms_device dev;
    const char *core = (const char *)r;
    u32 s;

    for (s = 0; s < 8; s++)
        r[(0x300 + s * 0x20) / 4] = 0x100; /* protocol bits only, no owner */

    /* Heads 0..2 failed at capture. Head 0 now answers display 0x200; head 1 fails
     * again but owns SOR3; head 2 fails again and owns nothing. */
    memset(&dev, 0, sizeof(dev));
    dev.fw_query_failed_heads = 0x7;
    answer[0] = 0x200;
    answer[1] = -1;
    answer[2] = -1;
    r[(0x300 + 3 * 0x20) / 4] = 0x802;
    kms_retry_firmware_head_queries(&dev, core, 4);
    assert(dev.fw_query_failed_heads == 0);
    assert(dev.fw_heads == (BIT(0) | BIT(1)));
    assert(dev.fw_dpys == 0x200);

    /* A head that answers "nothing lit" is not added. */
    memset(&dev, 0, sizeof(dev));
    dev.fw_query_failed_heads = BIT(3);
    answer[3] = 0;
    kms_retry_firmware_head_queries(&dev, core, 4);
    assert(dev.fw_heads == 0 && dev.fw_dpys == 0 && dev.fw_query_failed_heads == 0);

    /* Nothing pending: no wake is sent. */
    memset(&dev, 0, sizeof(dev));
    assert(kms_wake_firmware_sinks(&dev, 0x200) == 0 && wakes == 0);

    /* 0x200 refuses its wake and 0x100 wakes: only a commit of 0x200 fails,
     * and 0x200 stays pending for the next commit. */
    dev.fw_wake_pending_dpys = 0x300;
    refuse_wake = 0x200;
    assert(kms_wake_firmware_sinks(&dev, 0x100) == 0);
    assert(dev.fw_wake_pending_dpys == 0x200);
    assert(kms_wake_firmware_sinks(&dev, 0x200) == -EIO);
    assert(dev.fw_wake_pending_dpys == 0x200);

    /* Once it wakes, its commit goes through and nothing is left pending. */
    refuse_wake = 0;
    assert(kms_wake_firmware_sinks(&dev, 0x200) == 0);
    assert(dev.fw_wake_pending_dpys == 0);
    for (s = 0; s < 32; s++)
        assert(!dev.dp_aux_lock[s].held);
    return 0;
}
"""


if __name__ == '__main__':
    unittest.main()
