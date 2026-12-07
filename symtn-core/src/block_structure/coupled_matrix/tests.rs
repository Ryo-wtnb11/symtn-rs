use super::*;

#[test]
fn side_places_first_sight_once_and_projects_what_it_stores() {
    let mut side = CoupledMatrixSide::<&str, (usize, usize)>::default();
    let overflow = || CoreError::ElementCountOverflow;
    let project = |placed: CoupledTreePlacement| (placed.offset, placed.dim);
    let place = |side: &mut CoupledMatrixSide<&'static str, (usize, usize)>, tree, dim| {
        side.place(tree, || Ok::<_, CoreError>(dim), overflow, project)
    };
    assert_eq!(place(&mut side, "a", 2).unwrap(), ((0, 2), true));
    assert_eq!(place(&mut side, "b", 3).unwrap(), ((2, 3), true));
    // A known tree keeps its first placement and never evaluates `dim`.
    let known = side.place(
        "a",
        || -> Result<usize, CoreError> { unreachable!("dim is evaluated only for a new tree") },
        overflow,
        project,
    );
    assert_eq!(known.unwrap(), ((0, 2), false));
    assert_eq!(side.extent(), 5);
    assert_eq!(
        place(&mut side, "c", usize::MAX),
        Err(CoreError::ElementCountOverflow)
    );
    assert!(side.get("c").is_none());
    assert_eq!(side.extent(), 5);

    let mut indexed = CoupledMatrixSide::<&str, usize>::default();
    indexed
        .place("x", || Ok::<_, CoreError>(4), overflow, |p| p.index)
        .unwrap();
    assert_eq!(
        indexed
            .place("y", || Ok::<_, CoreError>(1), overflow, |p| p.index)
            .unwrap(),
        (1, true)
    );
    indexed.clear();
    assert_eq!((indexed.len(), indexed.extent()), (0, 0));
}
