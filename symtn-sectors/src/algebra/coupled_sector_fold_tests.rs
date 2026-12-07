use super::*;

fn sector(id: usize) -> SectorId {
    SectorId::new(id)
}

#[test]
fn sealing_promotes_an_all_clean_accumulation_to_complete() {
    // What: the two conventions are stated once, at seal, so an
    // accumulation with nothing escaping is indistinguishable from a
    // provider that reported `Complete` directly.
    let mut builder = CoupledSectorFoldBuilder::default();
    builder.absorb(CoupledSectorFold::complete(vec![sector(2), sector(1)]));
    builder.absorb(CoupledSectorFold::complete(vec![sector(1)]));

    let sealed = builder.seal();
    assert!(sealed.is_fully_clean());
    assert_eq!(sealed.clean(), &[sector(1), sector(2)]);
    assert!(sealed.tainted().is_empty());
}

#[test]
fn tainted_anywhere_beats_clean_somewhere() {
    // What: a sector reported clean by one leg tuple and tainted by
    // another must not survive as clean — the taint is a statement about
    // trees that exist, the cleanliness only about the tuple that was
    // examined.
    let mut builder = CoupledSectorFoldBuilder::default();
    builder.absorb(CoupledSectorFold::complete(vec![sector(1), sector(3)]));
    builder.absorb(CoupledSectorFold::Partial {
        clean: vec![sector(3)],
        tainted: vec![sector(1)],
        out_of_table: vec!["27".to_owned()],
    });

    let sealed = builder.seal();
    assert!(!sealed.is_fully_clean());
    assert!(!sealed.is_unknown());
    assert_eq!(sealed.clean(), &[sector(3)]);
    assert_eq!(sealed.tainted(), &[sector(1)]);
    assert_eq!(sealed.out_of_table(), &["27".to_owned()]);
}

#[test]
fn an_unknown_split_anywhere_demotes_every_candidate() {
    // What: once the fold leaves the frontier shell the clean/tainted
    // split is not knowable, so no candidate may be reported clean —
    // including ones an earlier tuple certified.
    let mut builder = CoupledSectorFoldBuilder::default();
    builder.absorb(CoupledSectorFold::complete(vec![sector(1), sector(2)]));
    builder.absorb(CoupledSectorFold::Unknown {
        tainted: vec![sector(4)],
        out_of_table: Vec::new(),
    });

    let sealed = builder.seal();
    assert!(sealed.is_unknown());
    assert!(!sealed.is_fully_clean());
    assert!(sealed.clean().is_empty());
    assert_eq!(sealed.tainted(), &[sector(1), sector(2), sector(4)]);
}
