"""
Grid of face-on and edge-on disc projections for every snapshot of a Gadget-4 run.

Each snapshot gets a pair of adjacent panels (face-on x-y, then edge-on x-z), filled
row by row into an nrows x ncols grid (ncols must be even). Unused panels are hidden.
Face-on and edge-on panels each use their own logarithmic colour scale (Msun/kpc^2),
shared across all snapshots so the time evolution can be compared directly.

--layout stacked puts each snapshot's edge-on panel beneath its face-on panel (thinner, same
pixel size, true aspect ratio); --ncols is then the number of snapshots per row and the number
of rows follows from the number of snapshots. --ptype 1 projects the dark-matter halo.
--disc-frame rotates every snapshot into the frame of the inner stellar disc (disc_frame.py),
for discs that tilt or precess; by default the fixed simulation frame is used, centred on the
component's own centre of mass.

Usage:
    python plot_projection_grid.py /path/to/output [--nrows 5 --ncols 6 --extent 12 --zext 4] [--ptype 0]
    python plot_projection_grid.py /path/to/output --layout stacked --ncols 7 [--ptype 1 --extent 60 --zext 30]
"""
import os
import glob
import argparse
import numpy as np
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


def load_disc(fname, ptype=2, disc_frame=False, frame_rmax=4.0):
    with h5py.File(fname, 'r') as f:
        t = f['Header'].attrs['Time']
        pos = f['PartType%d/Coordinates' % ptype][:]
        mass = f['PartType%d/Masses' % ptype][:]
        if disc_frame:
            from disc_frame import disc_frame as frame
            xc, _, M = frame(f['PartType2/Coordinates'][:], f['PartType2/Velocities'][:],
                             f['PartType2/Masses'][:], rmax=frame_rmax)
            return t, (pos - xc) @ M, mass
    pos = pos - np.average(pos, axis=0, weights=mass)
    return t, pos, mass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('outdir')
    ap.add_argument('--nrows', type=int, default=5)
    ap.add_argument('--ncols', type=int, default=6)
    ap.add_argument('--extent', type=float, default=12.0, help='half-width in x, y [kpc]')
    ap.add_argument('--zext', type=float, default=4.0, help='half-height of edge-on panels [kpc]')
    ap.add_argument('--bins', type=int, default=150)
    ap.add_argument('--zbins', type=int, default=None,
                    help='vertical bins of the edge-on panels (default: same pixel size as face-on)')
    ap.add_argument('--every', type=int, default=1, help='plot every n-th snapshot (default 1 = all)')
    ap.add_argument('--ptype', type=int, default=2, help='particle type: 2 = stellar disc (default), 0 = gas, 1 = DM halo')
    ap.add_argument('--layout', choices=['side', 'stacked'], default='side',
                    help='side: face-on and edge-on panels side by side (default); stacked: edge-on beneath face-on')
    ap.add_argument('--disc-frame', action='store_true', help='project in the frame of the inner stellar disc')
    ap.add_argument('--frame-rmax', type=float, default=4.0, help='radius [kpc] defining the disc frame (default 4)')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    stacked = args.layout == 'stacked'
    if args.ncols % 2 and not stacked:
        raise SystemExit('ncols must be even (face-on + edge-on pairs)')

    snaps = sorted(glob.glob(os.path.join(args.outdir, 'snapshot_*.hdf5')))[::args.every]
    if stacked:
        args.nrows = -(-len(snaps) // args.ncols)
    npairs = args.nrows * args.ncols // (1 if stacked else 2)
    if len(snaps) > npairs:
        print('warning: %d snapshots but only %d slots; plotting the first %d' % (len(snaps), npairs, npairs))
        snaps = snaps[:npairs]

    L, Z, nb = args.extent, args.zext, args.bins
    nbz = args.zbins if args.zbins else max(10, int(round(nb * Z / L)))
    face_area = (2 * L / nb) ** 2
    edge_area = (2 * L / nb) * (2 * Z / nbz)

    maps = []
    for s in snaps:
        t, p, m = load_disc(s, args.ptype, args.disc_frame, args.frame_rmax)
        hf = np.histogram2d(p[:, 0], p[:, 1], bins=nb, range=[[-L, L], [-L, L]], weights=m)[0] / face_area
        he = np.histogram2d(p[:, 0], p[:, 2], bins=[nb, nbz], range=[[-L, L], [-Z, Z]], weights=m)[0] / edge_area
        maps.append((t, os.path.basename(s), hf, he))

    fv = np.concatenate([hf[hf > 0] for _, _, hf, _ in maps])
    ev = np.concatenate([he[he > 0] for _, _, _, he in maps])
    normf = LogNorm(vmin=np.percentile(fv, 1), vmax=fv.max())
    norme = LogNorm(vmin=np.percentile(ev, 1), vmax=ev.max())

    if stacked:
        fig = plt.figure(figsize=(2.3 * args.ncols, 2.3 * args.nrows * (1 + Z / L) * 1.12 + 0.4))
        outer = fig.add_gridspec(args.nrows, args.ncols, hspace=0.16, wspace=0.08,
                                 left=0.04, right=0.89, bottom=0.04, top=0.96)
    else:
        fig, axes = plt.subplots(args.nrows, args.ncols, figsize=(2.6 * args.ncols, 2.6 * args.nrows))
        axes = np.atleast_2d(axes)
    comp = {0: 'gas disc', 1: 'DM halo', 2: 'stellar disc'}.get(args.ptype, 'type %d' % args.ptype)
    for k in range(npairs):
        if stacked:
            r, c = divmod(k, args.ncols)
            inner = outer[r, c].subgridspec(2, 1, height_ratios=[1, Z / L], hspace=0.04)
            axf = fig.add_subplot(inner[0]); axe = fig.add_subplot(inner[1], sharex=axf)
        else:
            r, c = divmod(2 * k, args.ncols)
            axf, axe = axes[r, c], axes[r, c + 1]
        if k >= len(maps):
            axf.set_visible(False); axe.set_visible(False)
            continue
        t, name, hf, he = maps[k]
        imf = axf.imshow(hf.T, origin='lower', extent=[-L, L, -L, L], norm=normf, cmap='inferno',
                        interpolation='nearest')
        ime = axe.imshow(he.T, origin='lower', extent=[-L, L, -Z, Z], norm=norme, cmap='inferno',
                   interpolation='nearest', aspect='equal' if stacked else 'auto')
        if stacked:
            axf.text(0.04, 0.95, '%.0f Myr' % (t * 977.8), transform=axf.transAxes, color='w', fontsize=8, va='top')
            for a in (axf, axe):
                a.set_facecolor('black'); a.tick_params(labelsize=6)
            axf.tick_params(labelbottom=False)
            if c == 0:
                axf.set_ylabel('y [kpc]', fontsize=7); axe.set_ylabel('z [kpc]', fontsize=7)
            else:
                axf.tick_params(labelleft=False); axe.tick_params(labelleft=False)
            axe.set_xlabel('x [kpc]', fontsize=7)
            continue
        axf.set_title('%s  t=%.3f (face-on)' % (name.replace('snapshot_', '#').replace('.hdf5', ''), t), fontsize=8)
        axe.set_title('t=%.3f (edge-on, z ×%.0f)' % (t, L / Z), fontsize=8)
        for a in (axf, axe):
            a.tick_params(labelsize=6)
            a.set_facecolor('black')
        axf.set_xlabel('x [kpc]', fontsize=7); axf.set_ylabel('y [kpc]', fontsize=7)
        axe.set_xlabel('x [kpc]', fontsize=7); axe.set_ylabel('z [kpc]', fontsize=7)

    if stacked:
        fig.suptitle('%s, %s frame' % (comp, 'disc' if args.disc_frame else 'simulation'), fontsize=10)
    else:
        fig.tight_layout(rect=[0, 0, 0.90, 1])
    for x0, img, lab in ((0.915, imf, 'face-on'), (0.955, ime, 'edge-on')):
        cax = fig.add_axes([x0, 0.15, 0.01, 0.7])
        cb = fig.colorbar(img, cax=cax)
        cb.ax.tick_params(labelsize=7)
        cb.set_label(r'%s $\Sigma$ [M$_\odot$ kpc$^{-2}$]' % lab, fontsize=8)
    out = args.out or os.path.join(args.outdir, 'projection_grid%s%s%s.png' % (
        '' if args.ptype == 2 else '_type%d' % args.ptype, '_stacked' if stacked else '',
        '_discframe' if args.disc_frame else ''))
    fig.savefig(out, dpi=130)
    print('wrote', out, '(%d snapshots)' % len(maps))


if __name__ == '__main__':
    main()
