# Steering for the catalog pass (names-follow-the-rules §8)

The plan's §8 section is the authority for this node, and its done-when is
unchanged. Two lead rulings recorded on 2026-12-07 apply to this pass.

## The ion-only species densities are renamed as one family

Decision 20461f06, answered `rename-family`: "update whole family with ion".

A species density whose definition counts ions only, summed over charge
states with neutral atoms excluded, names the ion class. For example,
`beryllium_density_at_plasma_boundary` becomes
`beryllium_ion_density_at_plasma_boundary`. Its children and ratios move
with it in the same pass:
`flux_surface_averaged_beryllium_density_at_plasma_boundary` becomes
`flux_surface_averaged_beryllium_ion_density_at_plasma_boundary`. Parent and
child must never describe different populations.

- **Before the first reading,** enter the ruling in the rules file as a lead
  ruling, the way §7 entered its rulings. Then calibrate the readers at the
  version that carries it, as the done-when already requires.
- **Starting set.** The 28 names in
  `docs/evidence/fragments/names-follow-the-rules/deferred-rulings-digest.html`
  whose candidate spelling inserts `ion` are the starting set. Find every
  other live member of the same families: the same species and the same
  ion-only definition.
- **Repair path.** Rename each through the sanctioned edit path, with its
  definition kept or tightened so it states ions only.
- **Exception.** A member whose definition does count ions and neutrals
  together keeps the bare species, and is listed with that reason.
- **Record.** `catalog-pass.json` lists each renamed family with its members
  before and after.

## Edge cases inside this pass

The coordinator rules edge cases the two readers do not decide alike, under
the lead's delegation. List them in the record rather than guessing. Keep a
name unchanged where the rules file does not decide it.
