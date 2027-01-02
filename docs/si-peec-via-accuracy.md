# PEEC via-wall discretisation

The geometry adapter formerly snapped an entire plated via to its first valid
rim node (starting at +Y), although its barrel impedance was already based on
the actual drill diameter, plating and vertical span. The optional pinned
GroundTruth kernel itself already supports via-joint branch weights. The
adapter now retains the original verified primary per layer and partitions the
physical barrel impedance into angular joint shares.

- Sample the true drill rim just outside the hole (the same 1e-5 mm offset as
  the strict existing contact test). Angular quadrature is split at every
  intersecting cell edge analytically, as well as a fixed 128-angle subdivision
  for the footprint's copper intersection.
- A joint is eligible only where that physical rim has copper and the cell
  belongs to the original in-layer connected component of the primary. This
  preserves the original graph connectivity: replacing one link between
  layer components with multiple links between those same components cannot
  hide an open route. No nearest foreign net, artificial copper, or relaxed
  contact threshold is used.
- Original via/pin reservations take priority. A competing *extra* cell
  claimed by more than one via is excluded for all claimants, independent of
  traversal order. No distinct vias or terminals share a new numerical contact.
- The barrel is continuous, including the angular sectors not landing on a
  represented copper cell. Such sectors are handed to the nearest *verified*
  angular contact, or the old verified primary if none survives sampling.
  This is a bounded contact-spreading approximation, not a physical
  circumferential-wall or solder-contact field solution.
- A segment's branch share w has impedance Z_barrel/w. The positive shares
  sum to one, so equipotential pads give exactly the original barrel R+jwL;
  partitioned branches are not additional vias. Their signed complex currents
  are summed under the one original physical segment label.
- `via_contacts` exposes total physical segments, computational branches,
  number of contact layers/multi-cell contacts, competing extra cells, actual
  sampled foil contact arc fraction and the fraction of that contact mapped
  to verified cells. Low mapped coverage is explicitly warned, not passed as
  local field convergence. The 160k grid, frame, 85k copper-node, old contact,
  and connectivity gates remain. Additional branch count and memory gates apply.
- The helper `peec_via.coupling` computes external lead mutual from the true
  CAD vertical via axis, including nonzero vertical projection of tilted leads,
  rather than pretending a snapped cross-layer diagonal is the barrel. All
  partitions of one physical barrel have the same unit-current mutual;
  their currents are summed in the flux product. The pinned external source
  remains unchanged. In-plane strip width/series/inductance kernels stay native.
- Limits: no via-wall inter-sector magnetic coupling, circumferential current
  extraction, additional thermal-relief/contact spreading R, or full-wave
  solution. Grid conductors and port sampling still need independent spatial
  convergence. The accuracy claim is not a KCL tolerance or an absolute %
  against measurements.

Independent regression: run `solver/verify_si_via_accuracy.py` with the pinned
GroundTruth source on PYTHONPATH. The analytic circle-to-cell fractions,
barrel impedance reduction, disconnected/competing-node guard and physical
CAD/tilted mutual are checked independently. A strictly symmetric discrete
radial network gives four equal quarter-ampere branch currents and correct
KCL, impedance dissipation and grouped reporting at DC/20/140 MHz. A polygon
raster remains a separate accuracy source: the 4mm square/.6mm hole at .5mm
sub7 gave two sectors 0.24248 A and two 0.25752 A in the old strip raster,
despite equal weights. Thus perfect topology/KCL is not perfect orientation
or spatial accuracy.

In local private PCB2, via-only at .45/.43/.36mm sub7 retained the original
ports and passed KCL: 456 physical via segments split into 1233/1277/1557
branches, and 140MHz CAL transfer was 65.645+j2996.923,
62.781+j2756.724, 60.082+j2848.458 mOhm. This change resolves the obvious
single-node contact bias but does not independently establish convergence of
transfer impedance. The direct CAD port closure is a separate error source.
