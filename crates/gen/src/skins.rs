use lexq_core::{PackSplit, SplitMix64};

#[derive(Debug, Clone, Copy)]
pub struct DomainSkin {
    pub id: &'static str,
    pub entity_noun: &'static str,
    pub entity_plural: &'static str,
    pub order_verb: &'static str,
    pub before_phrase: &'static str,
    pub after_phrase: &'static str,
    pub slot_noun: &'static str,
    pub role_noun: &'static str,
    pub item_noun: &'static str,
    pub entities: &'static [&'static str],
    pub slots: &'static [&'static str],
    pub roles: &'static [&'static str],
    pub objects: &'static [&'static str],
}

pub const SKINS: &[DomainSkin] = &[
    DomainSkin {
        id: "maritime_berth",
        entity_noun: "vessel",
        entity_plural: "vessels",
        order_verb: "docked",
        before_phrase: "docked earlier than",
        after_phrase: "docked later than",
        slot_noun: "berth",
        role_noun: "cargo",
        item_noun: "manifest",
        entities: &[
            "Albatross", "Borealis", "Corsair", "Dolphin", "Endeavour", "Falcon", "Gannet",
            "Horizon", "Intrepid", "Javelin", "Kestrel", "Leviathan", "Mariner", "Nautilus",
            "Osprey", "Pelican", "Quest", "Resolute", "Sovereign", "Triton", "Ulysses", "Vanguard",
            "Wanderer", "Zephyr",
        ],
        slots: &[
            "Berth-1", "Berth-2", "Berth-3", "Berth-4", "Berth-5", "Berth-6", "Pier-A", "Pier-B",
            "Quay-East", "Quay-West", "Slip-7", "Slip-8",
        ],
        roles: &[
            "Grain", "Timber", "Copper", "Quartz", "Fuel", "Machinery", "Salt", "Coffee",
            "Cotton", "Steel", "Paper", "Glass",
        ],
        objects: &[
            "compass", "chronometer", "logbook", "sextant", "radio", "flare-kit", "beacon",
            "chart-roll", "key-card", "barometer", "tether", "winch-pin",
        ],
    },
    DomainSkin {
        id: "hospital_triage",
        entity_noun: "patient",
        entity_plural: "patients",
        order_verb: "seen",
        before_phrase: "examined before",
        after_phrase: "examined after",
        slot_noun: "bay",
        role_noun: "priority",
        item_noun: "chart",
        entities: &[
            "Alice", "Benjamin", "Clara", "David", "Elena", "Frank", "Grace", "Henry", "Iris",
            "Julian", "Klara", "Liam", "Maya", "Noah", "Olivia", "Peter", "Quinn", "Rosa",
            "Samuel", "Tessa", "Uriel", "Vera", "Walter", "Zoe",
        ],
        slots: &[
            "Bay-1", "Bay-2", "Bay-3", "Bay-4", "Bay-5", "Bay-6", "Ward-A", "Ward-B", "Unit-C",
            "Unit-D", "Room-10", "Room-12",
        ],
        roles: &[
            "Cardiology", "Neurology", "Orthopedics", "Pediatrics", "Radiology", "Surgery",
            "Trauma", "Vitals", "Triage", "Pharmacy", "Dental", "Optics",
        ],
        objects: &[
            "oximeter", "clipboard", "stethoscope", "bracelet", "dosimeter", "pager", "syringe-tray",
            "badge", "thermo-probe", "scan-disc", "folder", "timer",
        ],
    },
    DomainSkin {
        id: "chem_reagent",
        entity_noun: "vial",
        entity_plural: "vials",
        order_verb: "analyzed",
        before_phrase: "tested prior to",
        after_phrase: "tested subsequent to",
        slot_noun: "rack",
        role_noun: "grade",
        item_noun: "sample",
        entities: &[
            "Vial-A", "Vial-B", "Vial-C", "Vial-D", "Vial-E", "Vial-F", "Vial-G", "Vial-H",
            "Ampoule-1", "Ampoule-2", "Ampoule-3", "Ampoule-4", "Flask-K", "Flask-M", "Flask-N",
            "Flask-P", "Tube-Q", "Tube-R", "Tube-S", "Tube-T", "Beaker-W", "Beaker-X", "Beaker-Y",
            "Beaker-Z",
        ],
        slots: &[
            "Rack-1", "Rack-2", "Rack-3", "Rack-4", "Rack-5", "Tray-A", "Tray-B", "Hood-1",
            "Hood-2", "Vault-Cold", "Shelf-Top", "Bench-Mid",
        ],
        roles: &[
            "Acetone", "Benzene", "Cobalt", "Dextrose", "Ethanol", "Fluoride", "Glycerol",
            "Hexane", "Iodine", "Lithium", "Methanol", "Nitrate",
        ],
        objects: &[
            "pipette", "stopper", "filter", "stir-bar", "caliper", "label-tag", "cuvette",
            "spatula", "funnel", "cap-seal", "dropper", "thermometer",
        ],
    },
    DomainSkin {
        id: "rail_dispatch",
        entity_noun: "train",
        entity_plural: "trains",
        order_verb: "departed",
        before_phrase: "departed ahead of",
        after_phrase: "departed behind",
        slot_noun: "platform",
        role_noun: "corridor",
        item_noun: "token",
        entities: &[
            "Arrow-101", "Beacon-202", "Comet-303", "Delta-404", "Express-505", "Freight-606",
            "Glider-707", "Harbor-808", "Iron-909", "Jet-112", "Kestrel-214", "Liner-316",
            "Metro-418", "North-520", "Overland-622", "Pioneer-724", "Quick-826", "Rapid-928",
            "Silver-130", "Transit-232", "Union-334", "Valley-436", "West-538", "Zenith-640",
        ],
        slots: &[
            "Track-1", "Track-2", "Track-3", "Track-4", "Track-5", "Track-6", "Siding-A",
            "Siding-B", "Loop-North", "Loop-South", "Depot-East", "Depot-West",
        ],
        roles: &[
            "Alpine", "Coastal", "Central", "Eastern", "Harbor", "Highland", "Midland", "Northern",
            "River", "Southern", "Suburban", "Western",
        ],
        objects: &[
            "signal-key", "brake-pin", "waybill", "lantern", "whistle", "seal-tag", "radio-pack",
            "relay-card", "fuse-box", "log-sheet", "flag-set", "lock-bolt",
        ],
    },
    DomainSkin {
        id: "satellite_pass",
        entity_noun: "orbiter",
        entity_plural: "orbiters",
        order_verb: "transmitted",
        before_phrase: "crossed the horizon before",
        after_phrase: "crossed the horizon after",
        slot_noun: "dish",
        role_noun: "band",
        item_noun: "packet",
        entities: &[
            "Astra-1", "Beacon-2", "Cygnus-3", "Draco-4", "Echo-5", "Flux-6", "Geo-7", "Helios-8",
            "Ion-9", "Juno-10", "Kepler-11", "Luna-12", "Mira-13", "Nova-14", "Orion-15",
            "Pulsar-16", "Quasar-17", "Relay-18", "Solaris-19", "Terra-20", "Ursa-21", "Vega-22",
            "Wave-23", "Zenon-24",
        ],
        slots: &[
            "Dish-1", "Dish-2", "Dish-3", "Dish-4", "Dish-5", "Array-A", "Array-B", "Pad-North",
            "Pad-South", "Tower-East", "Tower-West", "Link-9",
        ],
        roles: &[
            "Ka-Band", "Ku-Band", "L-Band", "S-Band", "X-Band", "Optical", "UHF", "VHF",
            "Telemetry", "Radar", "Infrared", "Beacon",
        ],
        objects: &[
            "ephemeris", "cipher-key", "clock-sync", "doppler-log", "transponder", "frame-id",
            "beacon-code", "sensor-bus", "star-map", "power-rail", "filter-cap", "dish-lock",
        ],
    },
    DomainSkin {
        id: "rare_book_vault",
        entity_noun: "codex",
        entity_plural: "codices",
        order_verb: "cataloged",
        before_phrase: "dated earlier than",
        after_phrase: "dated later than",
        slot_noun: "shelf",
        role_noun: "curator",
        item_noun: "folio",
        entities: &[
            "Aldine", "Bodley", "Caxton", "Domesday", "Elzevir", "Folio-IX", "Gutenberg",
            "Harleian", "Isidore", "Jenson", "Kells", "Lindisfarne", "Mazarin", "Nuremberg",
            "Oxyrhynchus", "Plantin", "Quarto-V", "Rubric", "Sinaiticus", "Turin", "Utrecht",
            "Vatican-B", "Westminster", "Zohar",
        ],
        slots: &[
            "Shelf-1", "Shelf-2", "Shelf-3", "Shelf-4", "Shelf-5", "Case-A", "Case-B", "Vault-1",
            "Vault-2", "Drawer-C", "Cabinet-D", "Desk-E",
        ],
        roles: &[
            "Latin", "Greek", "Botany", "Astronomy", "Cartography", "Music", "Medicine", "Law",
            "History", "Geometry", "Optics", "Grammar",
        ],
        objects: &[
            "bookmark", "magnifier", "gloves", "parchment", "ink-pot", "vellum-strip", "seal-wax",
            "brass-clasp", "ledger", "ribbon", "weight-bag", "hygrometer",
        ],
    },
    DomainSkin {
        id: "museum_wing",
        entity_noun: "artifact",
        entity_plural: "artifacts",
        order_verb: "mounted",
        before_phrase: "installed before",
        after_phrase: "installed after",
        slot_noun: "gallery",
        role_noun: "era",
        item_noun: "crate",
        entities: &[
            "Amphora", "Bronze-Axe", "Chalice", "Diadem", "Ewer", "Fibula", "Goblet", "Helmet",
            "Idol", "Jade-Disc", "Krater", "Locket", "Mosaic", "Necklace", "Obelisk", "Pendant",
            "Quiver", "Reliquary", "Scepter", "Tablet", "Urn", "Vase", "Watch", "Zither",
        ],
        slots: &[
            "Gallery-1", "Gallery-2", "Gallery-3", "Gallery-4", "Gallery-5", "Hall-A", "Hall-B",
            "Alcove-East", "Alcove-West", "Rotunda", "Atrium", "Annex-3",
        ],
        roles: &[
            "Archaic", "Bronze", "Classical", "Dynastic", "Early-Iron", "Gothic", "Hellenic",
            "Imperial", "Medieval", "Neolithic", "Renaissance", "Victorian",
        ],
        objects: &[
            "plinth-key", "uv-meter", "label-card", "foam-pad", "crate-tag", "loan-form",
            "light-hood", "mount-pin", "brace", "brush", "scale-bar", "moisture-pack",
        ],
    },
    DomainSkin {
        id: "culinary_prep",
        entity_noun: "dish",
        entity_plural: "dishes",
        order_verb: "plated",
        before_phrase: "served before",
        after_phrase: "served after",
        slot_noun: "station",
        role_noun: "course",
        item_noun: "utensil",
        entities: &[
            "Bisque", "Consomme", "Dumpling", "Eclair", "Frittata", "Gnocchi", "Hummus", "Insalata",
            "Julienne", "Kebabs", "Lasagna", "Macaron", "Noodles", "Omelette", "Paella", "Quiche",
            "Risotto", "Souffle", "Tartare", "Udon", "Veloute", "Waffle", "Ziti", "Brioche",
        ],
        slots: &[
            "Station-1", "Station-2", "Station-3", "Station-4", "Station-5", "Grill-A", "Oven-B",
            "Pass-East", "Pass-West", "Pantry-1", "Pastry-2", "Cold-Line",
        ],
        roles: &[
            "Starter", "Soup", "Salad", "Seafood", "Roast", "Pasta", "Pastry", "Dessert",
            "Garnish", "Bakery", "Sauce", "Tasting",
        ],
        objects: &[
            "whisk", "ladle", "spatula", "timer", "thermometer", "tongs", "piping-bag", "zester",
            "strainer", "skillet", "mandoline", "scale",
        ],
    },
    DomainSkin {
        id: "ci_runner",
        entity_noun: "job",
        entity_plural: "jobs",
        order_verb: "executed",
        before_phrase: "finished before",
        after_phrase: "finished after",
        slot_noun: "runner",
        role_noun: "stage",
        item_noun: "token",
        entities: &[
            "Job-Alpha", "Job-Beta", "Job-Gamma", "Job-Delta", "Job-Epsilon", "Job-Zeta",
            "Job-Eta", "Job-Theta", "Job-Iota", "Job-Kappa", "Job-Lambda", "Job-Mu", "Job-Nu",
            "Job-Xi", "Job-Omicron", "Job-Pi", "Job-Rho", "Job-Sigma", "Job-Tau", "Job-Upsilon",
            "Job-Phi", "Job-Chi", "Job-Psi", "Job-Omega",
        ],
        slots: &[
            "Node-01", "Node-02", "Node-03", "Node-04", "Node-05", "Node-06", "Pool-A", "Pool-B",
            "Pool-C", "Shard-1", "Shard-2", "Shard-3",
        ],
        roles: &[
            "Lint", "Compile", "UnitTest", "Integration", "Package", "Sign", "Benchmark", "Fuzz",
            "Audit", "Publish", "Deploy", "Verify",
        ],
        objects: &[
            "cache-key", "lockfile", "artifact-zip", "signing-cert", "env-token", "tarball",
            "checksum", "manifest", "docker-layer", "wheel", "header-file", "log-bundle",
        ],
    },
    DomainSkin {
        id: "greenhouse_bay",
        entity_noun: "cultivar",
        entity_plural: "cultivars",
        order_verb: "harvested",
        before_phrase: "bloomed earlier than",
        after_phrase: "bloomed later than",
        slot_noun: "bench",
        role_noun: "zone",
        item_noun: "tool",
        entities: &[
            "Aster", "Basil", "Camellia", "Dahlia", "Edelweiss", "Fern", "Geranium", "Hibiscus",
            "Iris-Blue", "Jasmine", "Kale", "Lavender", "Marigold", "Narcissus", "Orchid",
            "Peony", "Quince", "Rosemary", "Sage", "Thyme", "Verbena", "Wisteria", "Yarrow",
            "Zinnia",
        ],
        slots: &[
            "Bench-1", "Bench-2", "Bench-3", "Bench-4", "Bench-5", "Row-A", "Row-B", "Dome-East",
            "Dome-West", "Mist-Zone", "Shade-House", "Sun-Bay",
        ],
        roles: &[
            "Low-Lux", "Mid-Lux", "High-Lux", "Humid", "Arid", "Cool", "Warm", "Hydro", "Loam",
            "Peat", "Sand", "Terrace",
        ],
        objects: &[
            "pruner", "trowel", "ph-meter", "sprayer", "seed-tray", "stake", "twine", "valve-key",
            "moisture-rod", "tag-clip", "sieve", "watering-can",
        ],
    },
    DomainSkin {
        id: "dig_strata",
        entity_noun: "stratum",
        entity_plural: "strata",
        order_verb: "excavated",
        before_phrase: "deposited earlier than",
        after_phrase: "deposited later than",
        slot_noun: "trench",
        role_noun: "horizon",
        item_noun: "kit",
        entities: &[
            "Layer-A1", "Layer-B2", "Layer-C3", "Layer-D4", "Layer-E5", "Layer-F6", "Layer-G7",
            "Layer-H8", "Pit-01", "Pit-02", "Pit-03", "Pit-04", "Locus-K", "Locus-M", "Locus-N",
            "Locus-P", "Seam-Q", "Seam-R", "Seam-S", "Seam-T", "Bed-W", "Bed-X", "Bed-Y", "Bed-Z",
        ],
        slots: &[
            "Trench-1", "Trench-2", "Trench-3", "Trench-4", "Trench-5", "Grid-A", "Grid-B",
            "Sector-North", "Sector-South", "Quad-East", "Quad-West", "Core-9",
        ],
        roles: &[
            "Alluvial", "Basalt", "Clay", "Dolomite", "Flint", "Gravel", "Humus", "Limestone",
            "Marl", "Ochre", "Silt", "Tuff",
        ],
        objects: &[
            "trowel", "grid-peg", "brush", "sieve", "plummet", "camera-card", "sample-bag",
            "compass", "level-rod", "tag-strip", "notebook", "caliper",
        ],
    },
    DomainSkin {
        id: "hangar_bay",
        entity_noun: "airframe",
        entity_plural: "airframes",
        order_verb: "cleared",
        before_phrase: "inspected before",
        after_phrase: "inspected after",
        slot_noun: "hangar",
        role_noun: "crew",
        item_noun: "gauge",
        entities: &[
            "Airframe-11", "Airframe-22", "Airframe-33", "Airframe-44", "Airframe-55",
            "Airframe-66", "Airframe-77", "Airframe-88", "Glider-A", "Glider-B", "Hawk-01",
            "Hawk-02", "Jet-C1", "Jet-C2", "Kite-D1", "Kite-D2", "Lark-E1", "Lark-E2",
            "Nimbus-F1", "Nimbus-F2", "Rotor-G1", "Rotor-G2", "Swift-H1", "Swift-H2",
        ],
        slots: &[
            "Bay-Alpha", "Bay-Bravo", "Bay-Charlie", "Bay-Delta", "Bay-Echo", "Apron-1", "Apron-2",
            "Dock-North", "Dock-South", "Ramp-East", "Ramp-West", "Pad-0",
        ],
        roles: &[
            "Avionics", "Hydraulics", "Airframe", "Propulsion", "Fuel", "LandingGear", "Radar",
            "Cabin", "Optics", "De-Ice", "Rigging", "Electrical",
        ],
        objects: &[
            "torque-wrench", "pitot-cover", "chock-pin", "oil-gauge", "multimeter", "logbook",
            "seal-wire", "borescope", "headset", "pressure-cap", "tag-flag", "fuel-dipstick",
        ],
    },
    DomainSkin {
        id: "observatory_dome",
        entity_noun: "telescope",
        entity_plural: "telescopes",
        order_verb: "calibrated",
        before_phrase: "aligned before",
        after_phrase: "aligned after",
        slot_noun: "dome",
        role_noun: "filter",
        item_noun: "instrument",
        entities: &[
            "Altair-1", "Bellatrix-2", "Capella-3", "Deneb-4", "Elnath-5", "Fomalhaut-6",
            "Gienah-7", "Hamal-8", "Izar-9", "Kaus-10", "Markab-11", "Mizar-12", "Nunki-13",
            "Pollux-14", "Procyon-15", "Rasal-16", "Regulus-17", "Rigel-18", "Sadr-19",
            "Shaula-20", "Sirius-21", "Spica-22", "Thuban-23", "Wezen-24",
        ],
        slots: &[
            "Dome-1", "Dome-2", "Dome-3", "Dome-4", "Dome-5", "Pier-North", "Pier-South",
            "Ridge-A", "Ridge-B", "Vault-Opt", "Tower-1", "Tower-2",
        ],
        roles: &[
            "Hydrogen", "Infrared", "Optical", "Ultraviolet", "Coronagraph", "Polarimeter",
            "Spectrograph", "Photometry", "WideField", "DeepSky", "Solar", "Transit",
        ],
        objects: &[
            "eyepiece", "collimator", "finder-scope", "dew-shield", "star-chart", "barlow-lens",
            "shutter-key", "flat-panel", "cryo-probe", "guide-cam", "prism-tray", "cover-cap",
        ],
    },
    DomainSkin {
        id: "subsea_cable",
        entity_noun: "repeater",
        entity_plural: "repeaters",
        order_verb: "commissioned",
        before_phrase: "tested prior to",
        after_phrase: "tested after",
        slot_noun: "station",
        role_noun: "segment",
        item_noun: "module",
        entities: &[
            "Abyss-A", "Bathy-B", "Coral-C", "Drift-D", "Eddy-E", "Fathom-F", "Gale-G",
            "Hadal-H", "Inlet-J", "Jetty-K", "Kelp-L", "Lagoon-M", "Manta-N", "Nadir-P",
            "Oceanus-Q", "Pelagic-R", "Quay-S", "Reef-T", "Shoal-U", "Trench-V", "Upwell-W",
            "Vent-X", "Wake-Y", "Zonal-Z",
        ],
        slots: &[
            "Shore-1", "Shore-2", "Landing-A", "Landing-B", "Hub-East", "Hub-West",
            "Vault-3", "Vault-4", "Node-S1", "Node-S2", "Trunk-N", "Trunk-S",
        ],
        roles: &[
            "Atlantic", "Baltic", "Celtic", "Iberian", "Nordic", "RedSea",
            "Pacific", "Tasman", "Aegean", "Bering", "Coral", "Java",
        ],
        objects: &[
            "splice-kit", "otdr-unit", "amp-card", "seal-boot", "power-shunt", "fiber-reel",
            "pressure-cell", "anchor-pin", "volt-probe", "clamp-ring", "buoy-tag", "sonar-pinger",
        ],
    },
    DomainSkin {
        id: "symphony_hall",
        entity_noun: "soloist",
        entity_plural: "soloists",
        order_verb: "rehearsed",
        before_phrase: "performed before",
        after_phrase: "performed after",
        slot_noun: "stand",
        role_noun: "section",
        item_noun: "score",
        entities: &[
            "Ariadne", "Brahms-1", "Chopin-2", "Dvorak-3", "Elgar-4", "Faure-5", "Grieg-6",
            "Handel-7", "Ives-8", "Joplin-9", "Kodaly-10", "Liszt-11", "Mahler-12", "Nielsen-13",
            "Orff-14", "Puccini-15", "Ravel-16", "Sibelius-17", "Tallis-18", "Verdi-19",
            "Vivaldi-20", "Weber-21", "Ysay-22", "Zemlinsky-23",
        ],
        slots: &[
            "Stand-1", "Stand-2", "Stand-3", "Stand-4", "Stand-5", "Podium-A", "Podium-B",
            "Riser-Left", "Riser-Right", "Pit-Front", "Pit-Back", "Stage-C",
        ],
        roles: &[
            "Strings", "Woodwind", "Brass", "Percussion", "Continuo", "Harp",
            "Chamber", "Chorus", "Overture", "Finale", "Encore", "Prelude",
        ],
        objects: &[
            "baton", "metronome", "tuner-fork", "rosin-cake", "mute-cup", "reed-case",
            "folio-score", "page-clip", "mallet-pair", "bow-wrap", "pedal-pad", "chin-rest",
        ],
    },
    DomainSkin {
        id: "biotech_fermentor",
        entity_noun: "bioreactor",
        entity_plural: "bioreactors",
        order_verb: "inoculated",
        before_phrase: "sampled earlier than",
        after_phrase: "sampled later than",
        slot_noun: "bay",
        role_noun: "strain",
        item_noun: "probe",
        entities: &[
            "Reactor-01", "Reactor-02", "Reactor-03", "Reactor-04", "Reactor-05", "Reactor-06",
            "Vessel-A1", "Vessel-A2", "Vessel-B1", "Vessel-B2", "Seed-K1", "Seed-K2",
            "Batch-M1", "Batch-M2", "Batch-N1", "Batch-N2", "Train-P1", "Train-P2",
            "Unit-R1", "Unit-R2", "Loop-T1", "Loop-T2", "Cell-V1", "Cell-V2",
        ],
        slots: &[
            "Bay-1", "Bay-2", "Bay-3", "Bay-4", "Bay-5", "Clean-A", "Clean-B",
            "Cold-Room", "Incubator-1", "Incubator-2", "Skid-East", "Skid-West",
        ],
        roles: &[
            "Yeast", "Lacto", "Enzyme", "Peptide", "Lipid", "Buffer",
            "Culture", "Feed", "Harvest", "Clarify", "Diafilter", "Lyophilize",
        ],
        objects: &[
            "do-probe", "ph-sensor", "sparger", "impeller", "sample-port", "baffle",
            "check-valve", "filter-cart", "harvest-bag", "clamp-lock", "thermo-well", "pump-head",
        ],
    },
    DomainSkin {
        id: "polar_outpost",
        entity_noun: "sled",
        entity_plural: "sleds",
        order_verb: "dispatched",
        before_phrase: "departed camp before",
        after_phrase: "departed camp after",
        slot_noun: "depot",
        role_noun: "corridor",
        item_noun: "beacon",
        entities: &[
            "Aurora-1", "Boreal-2", "Crevasse-3", "Drift-4", "Erebus-5", "Frost-6", "Glacier-7",
            "Husky-8", "Icecap-9", "Jokul-10", "Kodiak-11", "Lichen-12", "Moraine-13", "Nansen-14",
            "Oslo-15", "Packice-16", "Quartz-17", "Rime-18", "Serac-19", "Tundra-20",
            "Umiak-21", "Vostok-22", "Weddell-23", "Yukon-24",
        ],
        slots: &[
            "Depot-1", "Depot-2", "Depot-3", "Depot-4", "Depot-5", "Camp-Alpha", "Camp-Bravo",
            "Pass-North", "Pass-South", "Shelf-East", "Shelf-West", "Hut-9",
        ],
        roles: &[
            "Glaciology", "Weather", "Supply", "Survey", "Core-Drill", "Relay",
            "Mapping", "Rescue", "Telemetry", "Seismic", "Magnetics", "Escort",
        ],
        objects: &[
            "ice-axe", "crampon", "gps-beacon", "snow-probe", "fuel-flask", "rope-coil",
            "wind-meter", "ski-wax", "flare-tube", "compass-pod", "sat-phone", "stove-key",
        ],
    },
    DomainSkin {
        id: "grid_substation",
        entity_noun: "feeder",
        entity_plural: "feeders",
        order_verb: "energized",
        before_phrase: "closed before",
        after_phrase: "closed after",
        slot_noun: "bus",
        role_noun: "zone",
        item_noun: "relay",
        entities: &[
            "Breaker-1A", "Breaker-1B", "Breaker-2A", "Breaker-2B", "Breaker-3A", "Breaker-3B",
            "Feeder-N1", "Feeder-N2", "Feeder-S1", "Feeder-S2", "Line-E1", "Line-E2",
            "Line-W1", "Line-W2", "Tie-C1", "Tie-C2", "Tap-K1", "Tap-K2",
            "Bank-T1", "Bank-T2", "Loop-R1", "Loop-R2", "Ring-Z1", "Ring-Z2",
        ],
        slots: &[
            "Bus-1", "Bus-2", "Bus-3", "Bus-4", "Bus-5", "Bay-North", "Bay-South",
            "Yard-A", "Yard-B", "Switch-1", "Switch-2", "Tie-Bus",
        ],
        roles: &[
            "Hydro", "Solar", "Wind", "Industrial", "Transit", "Hospital",
            "Harbor", "District", "Reserve", "Intertie", "Storage", "Campus",
        ],
        objects: &[
            "relay-card", "ct-clamp", "volt-meter", "ground-rod", "fuse-link", "lock-tag",
            "sync-scope", "fault-log", "phase-probe", "bushing-cap", "surge-pin", "test-plug",
        ],
    },
];

pub fn pick_skin_for_split(rng: &mut SplitMix64, split: PackSplit) -> (&'static DomainSkin, u16) {
    let mut allowed = [0usize; 32];
    let mut count = 0usize;
    for i in 0..SKINS.len() {
        if split.allows_pool_idx(i) && count < allowed.len() {
            allowed[count] = i;
            count += 1;
        }
    }
    if count == 0 {
        let idx = rng.gen_range_usize(SKINS.len());
        return (&SKINS[idx], idx as u16);
    }
    let pick = allowed[rng.gen_range_usize(count)];
    (&SKINS[pick], pick as u16)
}
