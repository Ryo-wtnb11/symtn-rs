use super::*;

fn step(lhs: usize, rhs: usize, result: usize, labels: &[&str]) -> ContractionStep {
    ContractionStep::new(
        TensorId::new(lhs),
        TensorId::new(rhs),
        TensorId::new(result),
        0,
        labels.iter().map(|l| TemporaryLabel::new(*l)).collect(),
    )
}

#[test]
fn children_and_leaves_traverse_the_tree() {
    // Chain of 3 inputs: (0,1)->3, (3,2)->4.
    let steps = vec![step(0, 1, 3, &["a", "c"]), step(3, 2, 4, &["a", "d"])];
    let tree = ContractionTree::from_steps(3, &steps).unwrap();

    assert!(!tree.is_leaf());
    assert_eq!(tree.leaf_count(), 3);
    let mut leaves = tree.leaves();
    leaves.sort_by_key(|t| t.index());
    assert_eq!(
        leaves,
        vec![TensorId::new(0), TensorId::new(1), TensorId::new(2)]
    );

    let (lhs, rhs) = tree.children().unwrap();
    // One child is the (0,1) subtree (2 leaves), the other a leaf (tensor 2).
    let counts = [lhs.leaf_count(), rhs.leaf_count()];
    assert!(counts.contains(&1) && counts.contains(&2));
    // The leaf child has no children.
    let leaf_child = if lhs.is_leaf() { lhs } else { rhs };
    assert!(leaf_child.children().is_none());
}
