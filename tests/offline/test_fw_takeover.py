"""Compile the firmware-takeover code against a synthetic register file and mocked RM.

After a firmware-lit boot (VBIOS/GOP), kms_release_firmware_heads() detaches only the
SORs and windows the firmware heads own. These helpers pick them from the Core
channel's SOR_SET_CONTROL owner mask and WINDOW_SET_CONTROL owner. A head whose
capture query failed is asked again, then identified by its SOR. The firmware's DP links
are handed over once the GPU's UHBR support is known and manual DP mode is on; until
then they stay pending, like a sink whose wake was not confirmed, also across a device
close and reopen.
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


def block(text, first, last):
    a = text.index(first)
    return text[a:text.index(last, a) + len(last)]


def build_and_run(fixture, functions, name):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / 'test'
        subprocess.run([*cc_cmd(), '-std=gnu11', '-Wall', '-Werror',
                        '-x', 'c', '-', '-o', str(exe)], check=True, text=True,
                       input=fixture.replace('HELPERS', functions))
        run_probe(exe, name)


class FirmwareTakeoverTests(unittest.TestCase):
    def test_owned_sors_and_windows(self):
        text = SOURCE.read_text()
        functions = '\n'.join(helper(text, sig) for sig in (
            'u32 kms_fw_owned_sors',
            'u32 kms_fw_owned_windows',
        ))
        build_and_run(FIXTURE, functions, 'fw_takeover')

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
        # CA7D leaves an unreadable 0x600 alone; only the takeover needs a confirmed wake.
        train = helper(text, 'bool kms_train_dp_link_locked')
        self.assertIn('kms_dp_sink_wake(dev, dpy_id) == -EIO', train)

    def test_release_handover_and_wakes(self):
        text = SOURCE.read_text()
        limit = next(line for line in text.splitlines()
                     if line.startswith('#define KMS_FW_UHBR_UNKNOWN_COMMITS '))
        functions = limit + '\n' + '\n'.join(helper(text, sig) for sig in (
            'u32 kms_fw_owned_sors',
            'u32 kms_fw_owned_windows',
            'int kms_dpy_sor',
            'u32 kms_dp_dpys_on_sors',
            'void kms_retry_firmware_head_queries',
            'bool kms_dp_caps_uhbr',
            'int kms_dp_gpu_uhbr',
            'int kms_dp_sink_wake',
            'int kms_wake_firmware_sinks',
            'int kms_hand_over_firmware_links',
            'int kms_release_firmware_heads',
            'void kms_dp_refresh_sink_caps_gsp',
        ))
        build_and_run(HANDOVER_FIXTURE, functions, 'fw_takeover_handover')

    def test_pending_work_survives_close_and_reopen(self):
        text = SOURCE.read_text()
        functions = '\n'.join([
            block(text, '#define NV_RS_KMS_MAX_RETAINED_DSC 32U',
                  'nv_rs_retained_dsc_cleanups[NV_RS_KMS_MAX_RETAINED_DSC];'),
            helper(text, 'void kms_dp_retain_masks_locked'),
            helper(text, 'void kms_dp_retain_pending_cleanups'),
            helper(text, 'void kms_dp_adopt_retained_cleanups_locked'),
        ])
        build_and_run(RETAIN_FIXTURE, functions, 'fw_takeover_retain')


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

HANDOVER_FIXTURE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
typedef uint8_t u8;
typedef uint32_t u32;
#define BIT(n) (1U << (n))
#define __iomem
#define EIO 5
#define EBUSY 16
#define ENODATA 61
#define ETIMEDOUT 110
#define readl(p) (*(const volatile u32 *)(p))
#define hweight32(x) ((u32)__builtin_popcount(x))
#define NVDISP_CORE_SOR_SET_CTRL_BASE 0x300
#define NVDISP_CORE_WIN_SET_CTRL_BASE 0x1000
#define NVDISP_HEAD_SET_DISPLAY_ID0 0x20
#define NV_RS_KMS_MAX_HEADS 4
#define NV0073_DP_GET_CAPS_SIZE_620 64U
#define pr_info(...) ((void)0)
#define pr_warn(...) ((void)0)
#define pr_warn_ratelimited(...) ((void)0)
#define usleep_range(a, b) ((void)0)
#define READ_ONCE(x) (x)
struct mutex { int held; };
struct nv_rs_modeset_dma_buf { void *cpu_va; };
struct nv_rs_kms_device {
    void __iomem *disp_bar0;
    struct { u32 max_sors, max_windows; } caps;
    bool hw_channels_ready, dp_uhbr_capable, dp_uhbr_known, dp_manual_enabled;
    struct nv_rs_modeset_dma_buf core_pb;
    u32 core_put, dp_dpy_mask;
    u32 fw_heads, fw_dpys, fw_released_dpys, fw_query_failed_heads, fw_wake_pending_dpys;
    u32 fw_uhbr_unknown_commits, dsc_disconnected_mask;
    struct mutex dp_aux_lock[32];
};
static struct mutex nv_rs_kms_lock;
static struct mutex *kms_dp_aux_mutex(struct nv_rs_kms_device *dev, u32 dpy)
{
    return &dev->dp_aux_lock[__builtin_ctz(dpy)];
}
static void mutex_lock(struct mutex *m) { assert(!m->held); m->held = 1; }
static void mutex_unlock(struct mutex *m) { assert(m->held); m->held = 0; }

/* Core channel: what the release pushes. */
static u32 pushes;
static int latch_rc;
static bool nvdisp_pb_make_room(void __iomem *ch, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 n)
{
    (void)ch; (void)pb; (void)put; (void)n;
    return true;
}
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 method, u32 data)
{
    (void)pb; (void)put; (void)method; (void)data;
    pushes++;
}
static u32 nvdisp_head_base(const struct nv_rs_kms_device *dev, u32 head)
{
    (void)dev;
    return 0x4000 + head * 0x400;
}
static bool kms_core_update_notified(const struct nv_rs_kms_device *dev) { (void)dev; return true; }
static void nvdisp_push_clear_interlocks(struct nv_rs_kms_device *dev) { (void)dev; }
static int kms_core_update_latched(struct nv_rs_kms_device *dev) { (void)dev; return latch_rc; }

/* RM: per head SYSTEM_GET_ACTIVE (-1 no answer, else the displayId), per display
 * OR_GET_INFO (-1 no answer, else the SOR index), per SOR DP_GET_CAPS (-1 no answer,
 * 0 DP 1.4, 1 UHBR), SET_MANUAL_DISPLAYPORT. */
static int answer[NV_RS_KMS_MAX_HEADS], or_index[32], sor_caps[8];
static u32 caps_queries, manual_calls, powerdowns;
static bool refuse_manual;
static bool kms_query_firmware_head(struct nv_rs_kms_device *dev, u32 head, u32 *dpy)
{
    (void)dev;
    if (answer[head] < 0)
        return false;
    *dpy = (u32)answer[head];
    return true;
}
static bool kms_or_get_info(struct nv_rs_kms_device *dev, u32 dpy, u8 params[56])
{
    u32 index = (u32)or_index[__builtin_ctz(dpy)], type = 2;

    (void)dev;
    if (or_index[__builtin_ctz(dpy)] < 0)
        return false;
    memset(params, 0, 56);
    memcpy(params + 0x08, &index, 4);
    memcpy(params + 0x0c, &type, 4);
    return true;
}
static bool kms_query_dp_caps_gsp(struct nv_rs_kms_device *dev, u32 sor, u8 caps[64], u32 *len)
{
    u32 dp_vers = 0x2, uhbr = 0;

    (void)dev;
    caps_queries++;
    if (sor >= 8 || sor_caps[sor] < 0)
        return false;
    if (sor_caps[sor] == 1) {
        dp_vers = 0x6;
        uhbr = 0x3;
    }
    memset(caps, 0, 64);
    memcpy(caps + 0x0c, &dp_vers, 4);
    memcpy(caps + 0x10, &uhbr, 4);
    *len = 64;
    return true;
}
static bool kms_enable_dp_manual_mode_gsp(struct nv_rs_kms_device *dev)
{
    if (dev->dp_manual_enabled)
        return true;
    manual_calls++;
    if (refuse_manual)
        return false;
    dev->dp_manual_enabled = true;
    return true;
}

/* Sinks: DPCD 0x600 per display. */
static struct { u8 power; bool read_fail, refuse_d0; } sink[32];
static u32 aux_calls, refreshes;
static bool kms_dp_aux_transfer_gsp(struct nv_rs_kms_device *dev, u32 dpy, u32 addr, u8 *data,
                                    u32 len, bool is_write)
{
    u32 i = __builtin_ctz(dpy);

    aux_calls++;
    assert(kms_dp_aux_mutex(dev, dpy)->held && addr == 0x600 && len == 1);
    if (is_write) {
        if ((*data & 7) == 1 && sink[i].refuse_d0)
            return false;
        sink[i].power = *data;
        return true;
    }
    if (sink[i].read_fail)
        return false;
    *data = sink[i].power;
    return true;
}
static u32 kms_dp_ctrl_gsp(struct nv_rs_kms_device *dev, u32 dpy, u32 cmd, u32 data,
                           u32 *out_data, u32 *err, u32 *retry_ms)
{
    (void)out_data; (void)retry_ms;
    assert(kms_dp_aux_mutex(dev, dpy)->held && cmd == 0x83 && data == 0x600);
    assert(dev->dp_manual_enabled && (sink[__builtin_ctz(dpy)].power & 7) == 2);
    powerdowns |= dpy;
    *err = 0;
    return 0;
}
/* The caps read itself is not under test: count it and check the lock. */
static void kms_dp_refresh_sink_caps_locked(struct nv_rs_kms_device *dev, u32 dpy, bool connected,
                                            u32 gen)
{
    (void)connected; (void)gen;
    assert(kms_dp_aux_mutex(dev, dpy)->held);
    refreshes++;
}
HELPERS
static u32 r[0x2000 / 4];
static struct nv_rs_kms_device dev;

#define DP_A 0x100U    /* DP display the firmware lit, on SOR1 */
#define DP_B 0x400U    /* another DP display */
#define HDMI 0x4000U   /* not a DP display */

/* GA104 after the GOP: head 0 drives SOR1 and window 0, displaying DP_A; DP_B is on
 * SOR2. Every SOR answers DP_GET_CAPS without UHBR, RM takes manual mode, the sinks
 * wake. */
static void boot(void)
{
    u32 i;

    memset(&dev, 0, sizeof(dev));
    memset(sink, 0, sizeof(sink));
    memset(r, 0, sizeof(r));
    for (i = 0; i < 8; i++)
        r[(0x300 + i * 0x20) / 4] = 0x100;
    for (i = 0; i < 32; i++)
        r[(0x1000 + i * 0x80) / 4] = 0xf;
    r[(0x300 + 1 * 0x20) / 4] = 0x901;
    r[0x1000 / 4] = 0x0;
    for (i = 0; i < 32; i++) {
        or_index[i] = -1;
        sink[i].power = 1;
    }
    or_index[__builtin_ctz(DP_A)] = 1;
    or_index[__builtin_ctz(DP_B)] = 2;
    for (i = 0; i < 8; i++)
        sor_caps[i] = 0;
    for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++)
        answer[i] = 0;
    dev.disp_bar0 = r;
    dev.caps.max_sors = 4;
    dev.caps.max_windows = 8;
    dev.hw_channels_ready = true;
    dev.core_pb.cpu_va = r;
    dev.dp_dpy_mask = DP_A | DP_B;
    dev.fw_heads = BIT(0);
    dev.fw_dpys = DP_A;
    pushes = caps_queries = manual_calls = powerdowns = aux_calls = refreshes = 0;
    refuse_manual = false;
    latch_rc = 0;
}

static void no_lock_held(void)
{
    for (u32 i = 0; i < 32; i++)
        assert(!dev.dp_aux_lock[i].held);
}

int main(void)
{
    const char *core = (const char *)r;
    u32 pushed;

    /* Heads 0..2 failed at capture. Head 0 now answers display 0x200; head 1 fails again
     * but owns SOR3, which OR_GET_INFO gives DP_B; head 2 fails again and owns nothing. */
    boot();
    dev.fw_heads = 0;
    dev.fw_dpys = 0;
    dev.fw_query_failed_heads = 0x7;
    answer[0] = 0x200;
    answer[1] = -1;
    answer[2] = -1;
    r[(0x300 + 3 * 0x20) / 4] = 0x802;
    or_index[__builtin_ctz(DP_A)] = 1;
    or_index[__builtin_ctz(DP_B)] = 3;
    or_index[__builtin_ctz(HDMI)] = 3;  /* not a DP display: never asked */
    kms_retry_firmware_head_queries(&dev, core, 4);
    assert(dev.fw_query_failed_heads == 0);
    assert(dev.fw_heads == (BIT(0) | BIT(1)));
    assert(dev.fw_dpys == (0x200 | DP_B));

    /* A head that answers "nothing lit" is not added. */
    boot();
    dev.fw_heads = 0;
    dev.fw_dpys = 0;
    dev.fw_query_failed_heads = BIT(3);
    kms_retry_firmware_head_queries(&dev, core, 4);
    assert(dev.fw_heads == 0 && dev.fw_dpys == 0 && dev.fw_query_failed_heads == 0);

    /* An HDMI commit first: the heads are released and DP_A is handed over all the same,
     * since every SOR answered without UHBR. */
    boot();
    assert(kms_release_firmware_heads(&dev, HDMI) == 0);
    assert(dev.fw_heads == 0 && dev.fw_dpys == 0 && dev.fw_released_dpys == DP_A);
    assert(caps_queries == 2 && dev.dp_uhbr_known && !dev.dp_uhbr_capable);
    assert(dev.dp_manual_enabled && powerdowns == DP_A && sink[8].power == 1);
    assert(dev.fw_wake_pending_dpys == 0);
    /* Nothing is left: a later commit sends nothing. */
    pushed = pushes;
    assert(kms_release_firmware_heads(&dev, DP_A) == 0 && pushes == pushed && caps_queries == 2);
    no_lock_held();

    /* HDMI first while SOR2 does not answer: UHBR is unknown, so DP_A stays pending, its
     * commit fails, and manual mode is not sent. */
    boot();
    sor_caps[2] = -1;
    assert(kms_release_firmware_heads(&dev, HDMI) == 0);
    assert(dev.fw_heads == 0 && dev.fw_released_dpys == DP_A && dev.fw_dpys == DP_A);
    assert(!dev.dp_uhbr_known && manual_calls == 0 && powerdowns == 0);
    pushed = pushes;
    assert(kms_release_firmware_heads(&dev, DP_A) == -EIO);
    assert(pushes == pushed && dev.fw_dpys == DP_A && powerdowns == 0);
    /* SOR2 answers with UHBR: the GPU keeps automatic DP and the firmware's link. */
    sor_caps[2] = 1;
    assert(kms_release_firmware_heads(&dev, DP_A) == 0);
    assert(dev.dp_uhbr_capable && dev.fw_dpys == 0 && manual_calls == 0 && powerdowns == 0);

    /* The same, but SOR2 answers without UHBR: the handover runs with no head left. */
    boot();
    sor_caps[2] = -1;
    assert(kms_release_firmware_heads(&dev, HDMI) == 0 && dev.fw_dpys == DP_A);
    sor_caps[2] = 0;
    assert(kms_release_firmware_heads(&dev, DP_A) == 0);
    assert(dev.fw_dpys == 0 && powerdowns == DP_A && dev.dp_manual_enabled);

    /* A SOR no DP connector uses does not answer: it is not asked, and the handover runs. */
    boot();
    sor_caps[3] = -1;
    assert(kms_release_firmware_heads(&dev, HDMI) == 0);
    assert(caps_queries == 2 && dev.dp_uhbr_known && dev.fw_dpys == 0 && powerdowns == DP_A);

    /* RM does not say which SOR DP_B is on: the state is unknown and DP_A waits. */
    boot();
    or_index[__builtin_ctz(DP_B)] = -1;
    assert(kms_release_firmware_heads(&dev, DP_A) == -EIO);
    assert(!dev.dp_uhbr_known && manual_calls == 0 && dev.fw_dpys == DP_A);

    /* SOR2 never answers: after three enabling commits the links keep automatic DP. */
    boot();
    sor_caps[2] = -1;
    assert(kms_release_firmware_heads(&dev, HDMI) == 0 && dev.fw_dpys == DP_A);
    assert(kms_release_firmware_heads(&dev, DP_A) == -EIO && dev.fw_dpys == DP_A);
    assert(kms_release_firmware_heads(&dev, DP_A) == 0);
    assert(dev.fw_dpys == 0 && dev.fw_uhbr_unknown_commits == 3);
    assert(manual_calls == 0 && powerdowns == 0 && !dev.dp_uhbr_capable && !dev.dp_manual_enabled);

    /* An UHBR-capable GPU known from mode validation: no query, no manual mode. */
    boot();
    dev.dp_uhbr_capable = true;
    assert(kms_release_firmware_heads(&dev, DP_A) == 0);
    assert(caps_queries == 0 && manual_calls == 0 && powerdowns == 0 && dev.fw_dpys == 0);
    assert(dev.fw_released_dpys == DP_A);

    /* RM refuses manual mode: DP_A stays pending and fails; another commit goes through
     * and asks again; once RM takes it, the handover runs. */
    boot();
    refuse_manual = true;
    assert(kms_release_firmware_heads(&dev, DP_A) == -EIO);
    assert(dev.fw_heads == 0 && dev.fw_dpys == DP_A && powerdowns == 0 && manual_calls == 1);
    assert(kms_release_firmware_heads(&dev, HDMI) == 0 && manual_calls == 2);
    refuse_manual = false;
    assert(kms_release_firmware_heads(&dev, DP_A) == 0);
    assert(dev.fw_dpys == 0 && powerdowns == DP_A && manual_calls == 3);

    /* The Core update does not latch: the heads and links are kept for the next commit. */
    boot();
    latch_rc = -ETIMEDOUT;
    assert(kms_release_firmware_heads(&dev, DP_A) == -ETIMEDOUT);
    assert(dev.fw_heads == BIT(0) && dev.fw_dpys == DP_A && dev.fw_released_dpys == 0);
    assert(caps_queries == 0 && powerdowns == 0);

    /* The sink refuses D0 after the power-down: its commit fails until it wakes. A refused
     * D0 followed by an unreadable 0x600 is still not a wake. */
    boot();
    sink[8].refuse_d0 = true;
    assert(kms_release_firmware_heads(&dev, DP_A) == -EIO);
    assert(dev.fw_dpys == 0 && dev.fw_wake_pending_dpys == DP_A && sink[8].power == 2);
    sink[8].refuse_d0 = false;
    sink[8].read_fail = true;
    assert(kms_release_firmware_heads(&dev, DP_A) == -EIO);
    assert(dev.fw_wake_pending_dpys == DP_A && sink[8].power == 2);
    /* Another display's commit is not held up meanwhile. */
    assert(kms_release_firmware_heads(&dev, HDMI) == 0 && dev.fw_wake_pending_dpys == DP_A);
    sink[8].read_fail = false;
    assert(kms_release_firmware_heads(&dev, DP_A) == 0);
    assert(dev.fw_wake_pending_dpys == 0 && sink[8].power == 1);

    /* 0x600 cannot be read back after the power-down: the wake is not confirmed. */
    boot();
    sink[8].read_fail = true;
    assert(kms_release_firmware_heads(&dev, DP_A) == -EIO);
    assert(powerdowns == DP_A && dev.fw_wake_pending_dpys == DP_A && sink[8].power == 2);
    sink[8].read_fail = false;
    assert(kms_release_firmware_heads(&dev, DP_A) == 0 && sink[8].power == 1);

    /* An unplugged sink gets no AUX, and its commit still fails. When it comes back, the
     * connector refresh wakes it before the caps read; the next commit clears the bit. */
    boot();
    dev.fw_heads = 0;
    dev.fw_dpys = 0;
    dev.fw_wake_pending_dpys = DP_A;
    dev.dsc_disconnected_mask = DP_A;
    sink[8].power = 2;
    assert(kms_wake_firmware_sinks(&dev, DP_A) == -EIO && aux_calls == 0);
    assert(kms_wake_firmware_sinks(&dev, HDMI) == 0 && aux_calls == 0);
    kms_dp_refresh_sink_caps_gsp(&dev, DP_A, false, 0);
    assert(aux_calls == 0 && refreshes == 1 && sink[8].power == 2);
    dev.dsc_disconnected_mask = 0;
    kms_dp_refresh_sink_caps_gsp(&dev, DP_A, true, 0);
    assert(sink[8].power == 1 && refreshes == 2 && dev.fw_wake_pending_dpys == DP_A);
    assert(kms_wake_firmware_sinks(&dev, DP_A) == 0 && dev.fw_wake_pending_dpys == 0);
    /* With nothing pending, the refresh sends no wake. */
    aux_calls = 0;
    kms_dp_refresh_sink_caps_gsp(&dev, DP_A, true, 0);
    assert(aux_calls == 0 && refreshes == 3);
    assert(!nv_rs_kms_lock.held);

    /* Nothing pending: no wake is sent. */
    boot();
    dev.fw_heads = 0;
    dev.fw_dpys = 0;
    sink[8].read_fail = true;
    assert(kms_wake_firmware_sinks(&dev, DP_A) == 0);

    /* Two pending wakes: 0x200 refuses, 0x100 wakes; only a commit of 0x200 fails. */
    boot();
    sink[8].power = 2;
    sink[9].power = 2;
    sink[9].refuse_d0 = true;
    dev.fw_wake_pending_dpys = 0x300;
    assert(kms_wake_firmware_sinks(&dev, 0x100) == 0);
    assert(dev.fw_wake_pending_dpys == 0x200 && sink[8].power == 1);
    assert(kms_wake_firmware_sinks(&dev, 0x200) == -EIO);
    sink[9].refuse_d0 = false;
    assert(kms_wake_firmware_sinks(&dev, 0x200) == 0 && dev.fw_wake_pending_dpys == 0);
    no_lock_held();
    return 0;
}
"""

RETAIN_FIXTURE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef uint32_t u32;
typedef uint64_t u64;
struct mutex { int held; };
static void mutex_lock(struct mutex *m) { assert(!m->held); m->held = 1; }
static void mutex_unlock(struct mutex *m) { assert(m->held); m->held = 0; }
struct list_head { struct list_head *next, *prev; };
#define list_entry(p, t, m) ((t *)((char *)(p) - offsetof(t, m)))
#define list_for_each_entry(pos, head, m) \
    for (pos = list_entry((head)->next, __typeof__(*pos), m); &pos->m != (head); \
         pos = list_entry(pos->m.next, __typeof__(*pos), m))
struct nv_rs_kms_head_state { u32 hw_pending_cleanup_dpy_mask; };
struct nv_rs_kms_device {
    struct list_head link;
    u32 refcount, gpu_id, h_client;
    u32 fw_heads, fw_dpys, fw_released_dpys, fw_query_failed_heads, fw_wake_pending_dpys;
    u32 dsc_teardown_sink_mask, dsc_teardown_fec_mask, dsc_teardown_fec_ready_mask;
    u64 dsc_teardown_gen;
    struct nv_rs_kms_head_state heads[1];
};
static struct list_head nv_rs_kms_devices = { &nv_rs_kms_devices, &nv_rs_kms_devices };
static struct mutex nv_rs_kms_lock;
HELPERS
static void add(struct nv_rs_kms_device *d)
{
    d->link.next = nv_rs_kms_devices.next;
    d->link.prev = &nv_rs_kms_devices;
    nv_rs_kms_devices.next->prev = &d->link;
    nv_rs_kms_devices.next = &d->link;
}
int main(void)
{
    struct nv_rs_kms_device a, b, c, other;

    /* Device a on GPU 0x30 closes with DP link 0x100 released but not handed over and
     * sink 0x200 not woken. */
    memset(&a, 0, sizeof(a));
    a.gpu_id = 0x30;
    a.fw_dpys = 0x100;
    a.fw_released_dpys = 0x100;
    a.fw_wake_pending_dpys = 0x200;
    kms_dp_retain_pending_cleanups(&a, 0);
    assert(a.fw_dpys == 0 && a.fw_wake_pending_dpys == 0 && !nv_rs_kms_lock.held);

    /* A device on another GPU takes none of it. */
    memset(&other, 0, sizeof(other));
    other.gpu_id = 0x40;
    mutex_lock(&nv_rs_kms_lock);
    kms_dp_adopt_retained_cleanups_locked(&other);
    mutex_unlock(&nv_rs_kms_lock);
    assert(other.fw_dpys == 0 && other.fw_wake_pending_dpys == 0);

    /* The next device on GPU 0x30 takes both; no DSC work comes with them. */
    memset(&b, 0, sizeof(b));
    b.gpu_id = 0x30;
    mutex_lock(&nv_rs_kms_lock);
    kms_dp_adopt_retained_cleanups_locked(&b);
    mutex_unlock(&nv_rs_kms_lock);
    assert(b.fw_dpys == 0x100 && b.fw_released_dpys == 0x100 && b.fw_wake_pending_dpys == 0x200);
    assert(b.dsc_teardown_gen == 0 && b.dsc_teardown_sink_mask == 0);
    assert(b.heads[0].hw_pending_cleanup_dpy_mask == 0);
    /* Taken once: a third device finds nothing. */
    memset(&c, 0, sizeof(c));
    c.gpu_id = 0x30;
    mutex_lock(&nv_rs_kms_lock);
    kms_dp_adopt_retained_cleanups_locked(&c);
    mutex_unlock(&nv_rs_kms_lock);
    assert(c.fw_dpys == 0 && c.fw_wake_pending_dpys == 0);

    /* A link whose head was never released is not retained: the next capture finds it. */
    memset(&a, 0, sizeof(a));
    a.gpu_id = 0x30;
    a.fw_heads = 0x1;
    a.fw_dpys = 0x100;
    a.fw_wake_pending_dpys = 0x200;
    kms_dp_retain_pending_cleanups(&a, 0);
    assert(a.fw_dpys == 0x100 && a.fw_wake_pending_dpys == 0);
    memset(&b, 0, sizeof(b));
    b.gpu_id = 0x30;
    mutex_lock(&nv_rs_kms_lock);
    kms_dp_adopt_retained_cleanups_locked(&b);
    mutex_unlock(&nv_rs_kms_lock);
    assert(b.fw_dpys == 0 && b.fw_wake_pending_dpys == 0x200);

    /* A live device on the same GPU gets the work at once. */
    memset(&c, 0, sizeof(c));
    c.gpu_id = 0x30;
    c.refcount = 1;
    c.h_client = 1;
    add(&c);
    memset(&a, 0, sizeof(a));
    a.gpu_id = 0x30;
    a.fw_dpys = 0x800;
    a.fw_wake_pending_dpys = 0x1000;
    kms_dp_retain_pending_cleanups(&a, 0);
    assert(c.fw_dpys == 0x800 && c.fw_released_dpys == 0x800 && c.fw_wake_pending_dpys == 0x1000);
    assert(c.dsc_teardown_gen == 0 && c.heads[0].hw_pending_cleanup_dpy_mask == 0);
    memset(&b, 0, sizeof(b));
    b.gpu_id = 0x30;
    mutex_lock(&nv_rs_kms_lock);
    kms_dp_adopt_retained_cleanups_locked(&b);
    mutex_unlock(&nv_rs_kms_lock);
    assert(b.fw_dpys == 0 && b.fw_wake_pending_dpys == 0);
    return 0;
}
"""


if __name__ == '__main__':
    unittest.main()
