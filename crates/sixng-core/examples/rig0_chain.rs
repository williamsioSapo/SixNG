//! Write the RIG0 programs that pose an outfit's helper bones, in running
//! order, for `scripts/blender_rig0_live.py`.
//!
//! rig0_chain <game> <work> <out dir> <garment or set:rigset path>...
//!
//! Garments resolve through their own rig sets; the body's sets are named with
//! `set:`, e.g. `set:anim/rigset/ped/human/female/body/FR_000_Deformation`.
//! `anim.rpf` and `packs.rpf` must be indexed. The files written are game data:
//! keep them local.
use sixng_core::{bodyshape, classify::Kind, export::Workspace, meta7a::{asset_id, joaat}, names, resource::Resource};
use std::{collections::{BTreeSet, HashMap}, path::Path};

/// Groups that run on the posed skeleton, in order.
const GROUPS: [&str; 3] = ["deformation", "deformation[1]", "deformation[2]"];

/// Lower-detail stand-ins for a program that is already in the chain.
/// (`LOD3Core_Body_BaseDeformation` and friends are layers, not stand-ins.)
fn is_lod_stand_in(rig: &str) -> bool {
    let n = rig.rsplit('/').next().unwrap_or(rig);
    ["LOD1_Body_Shapes", "LOD2_Body_Shapes", "LOD3_Body_Shapes", "_LOD1_", "_LOD2_", "_LOD3_"].iter().any(|x| n.contains(x))
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() > 4, "rig0_chain <game> <work> <out dir> <garment or set:rigset path>...");
    names::set_work_dir(Path::new(&a[2]));
    let (game, out) = (Path::new(&a[1]), Path::new(&a[3]));
    let err = |e: String| anyhow::anyhow!(e);

    let sets = bodyshape::rig_sets(game).map_err(err)?;
    bodyshape::garment_rigs_for(game, "-").map_err(err)?; // builds index/garment_rigsets.json
    let links: serde_json::Value = serde_json::from_slice(&std::fs::read(Path::new(&a[2]).join("index/garment_rigsets.json"))?)?;

    let mut picks = BTreeSet::new();
    for name in &a[4..] {
        let hashes: Vec<u32> = match name.strip_prefix("set:") {
            Some(s) => vec![joaat(s)],
            None => links["sets"].get(format!("{:016x}", asset_id(name))).cloned().map(serde_json::from_value).transpose()?.unwrap_or_default(),
        };
        let before = picks.len();
        for e in hashes.iter().filter_map(|h| sets.get(h)).flatten() {
            let Some(g) = GROUPS.iter().position(|g| *g == e.group) else { continue };
            // pipelined@ programs only move values between blackboards
            if !e.dictionary.starts_with("pipelined") && !is_lod_stand_in(&e.rig) {
                picks.insert((g, e.priority, e.rig.clone()));
            }
        }
        println!("{name}: {} rig sets, {} new programs", hashes.len(), picks.len() - before);
    }
    // a shoe brings its own heel program, which replaces the bare foot's
    if picks.iter().any(|p| p.2.contains("/Heels_FH_")) {
        picks.retain(|p| !p.2.contains("Heels_BareFoot"));
    }
    // one program can sit in several sets: the first place wins
    let mut seen = BTreeSet::new();
    let order: Vec<_> = picks.into_iter().filter(|p| seen.insert(p.2.clone())).collect();

    let ws = Workspace::new(&a[1], &a[2]);
    let anim = ws.resolve("anim")?;
    let ix = ws.load_index(&anim)?;
    let mut blobs: HashMap<&str, Vec<u8>> = HashMap::new();
    for e in ix.entries.iter().filter(|e| e.kind == Kind::RageObj && e.usize >= 1 << 12 && !e.streams.is_empty()) {
        let Ok(r) = Resource::load_sys(&anim.path, e) else { continue };
        for (_, _, p) in &order {
            if !blobs.contains_key(p.as_str()) {
                if let Some(b) = bodyshape::dict_rig(&r, p) {
                    blobs.insert(p, b.to_vec());
                }
            }
        }
        if blobs.len() == order.len() {
            break;
        }
    }

    std::fs::create_dir_all(out)?;
    let mut rigs = Vec::new();
    for (g, pr, p) in &order {
        let Some(b) = blobs.get(p.as_str()) else {
            println!("missing: {p}");
            continue;
        };
        let file = format!("{:08x}.rig", joaat(p));
        std::fs::write(out.join(&file), b)?;
        rigs.push(serde_json::json!({"file": file, "name": p.rsplit('/').next(), "group": GROUPS[*g], "priority": pr}));
    }
    std::fs::write(out.join("chain.json"), serde_json::to_vec_pretty(&serde_json::json!({"rigs": rigs}))?)?;
    println!("{} programs written to {}", rigs.len(), out.display());
    Ok(())
}
