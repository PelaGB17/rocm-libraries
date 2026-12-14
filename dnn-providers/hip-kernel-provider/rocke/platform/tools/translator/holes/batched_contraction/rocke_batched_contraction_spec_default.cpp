/* hand fill: rocke_batched_contraction_spec_default (C-only ABI companion).
 *
 * Python:
 *     @dataclass(frozen=True)
 *     class BatchedContractionSpec(WarpTileBlockSizeMixin):
 *         tile: TileSpec                       # required, no default
 *         batch_shape: Tuple[int, ...] = field(default_factory=tuple)
 *         trait: TraitSpec = field(default_factory=TraitSpec)
 *         wave_size: int = 64
 *         block_size: int = 0
 *         name: str = "rocke_batched_contraction"
 *
 * The generated default cannot be derived: `tile` has no default and `trait`
 * is a default_factory whose C default lives in the gemm_universal header.
 * batch_shape's empty tuple is the memset (NULL, 0, 0). `tile` is required in
 * Python; like rocke_batched_gemm_spec_default() it is seeded from the
 * TileSpec() dataclass defaults so an unset C tile is a defined value. */
rocke_batched_contraction_spec_t rocke_batched_contraction_spec_default(void)
{
    rocke_batched_contraction_spec_t s;
    rocke_gemm_universal_spec_t base = rocke_gemm_universal_spec_default();
    memset(&s, 0, sizeof(s));
    s.tile = base.tile;
    s.trait = base.trait;
    s.wave_size = 64;
    s.name = "rocke_batched_contraction";
    return s;
}
