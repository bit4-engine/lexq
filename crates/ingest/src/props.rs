use lexq_core::pack::schema::{
    SUBTYPE_CITY, SUBTYPE_CONTINENT, SUBTYPE_COUNTRY, SUBTYPE_NATURAL_GEO, SUBTYPE_STRUCTURE,
    TYPE_ASTRONOMY, TYPE_AWARD, TYPE_CHEMICAL, TYPE_EVENT, TYPE_LANGUAGE, TYPE_ORG, TYPE_PERSON,
    TYPE_PLACE, TYPE_PRODUCT, TYPE_SPORT_TEAM, TYPE_TAXON, TYPE_WORK, VAL_KIND_DATE_ISO,
    VAL_KIND_ENTITY_IDX, VAL_KIND_QTY, VAL_KIND_STR,
};
use lexq_core::Lang;
use lexq_core::units::parse_unit;

pub struct PropDef {
    pub pid: u32,
    pub domain_mask: u32,
    pub label: &'static str,
    pub trigger_keywords: &'static str,
    pub range_kind: u8,
    pub is_functional: u8,
    pub is_temporal: u8,
}

pub const CURATED_PROPERTIES: &[PropDef] = &[
    // Temporal / Life
    PropDef { pid: 569, domain_mask: TYPE_PERSON, label: "date of birth", trigger_keywords: "born|birth|birth date|birthday", range_kind: VAL_KIND_DATE_ISO, is_functional: 1, is_temporal: 1 },
    PropDef { pid: 570, domain_mask: TYPE_PERSON, label: "date of death", trigger_keywords: "died|death|passed away", range_kind: VAL_KIND_DATE_ISO, is_functional: 1, is_temporal: 1 },
    PropDef { pid: 571, domain_mask: TYPE_ORG | TYPE_PLACE | TYPE_PRODUCT, label: "inception", trigger_keywords: "founded|established|formed|created|opened|built|inception", range_kind: VAL_KIND_DATE_ISO, is_functional: 1, is_temporal: 1 },
    PropDef { pid: 576, domain_mask: TYPE_ORG | TYPE_PLACE | TYPE_PRODUCT, label: "dissolved", trigger_keywords: "dissolved|abolished|closed|ended", range_kind: VAL_KIND_DATE_ISO, is_functional: 1, is_temporal: 1 },
    PropDef { pid: 580, domain_mask: TYPE_EVENT, label: "start time", trigger_keywords: "began|started|start date", range_kind: VAL_KIND_DATE_ISO, is_functional: 1, is_temporal: 1 },
    PropDef { pid: 582, domain_mask: TYPE_EVENT, label: "end time", trigger_keywords: "ended|concluded|end date", range_kind: VAL_KIND_DATE_ISO, is_functional: 1, is_temporal: 1 },
    PropDef { pid: 585, domain_mask: TYPE_EVENT, label: "point in time", trigger_keywords: "occurred|took place|happened", range_kind: VAL_KIND_DATE_ISO, is_functional: 1, is_temporal: 1 },
    PropDef { pid: 577, domain_mask: TYPE_WORK | TYPE_PRODUCT, label: "publication date", trigger_keywords: "published|released|premiered|issued", range_kind: VAL_KIND_DATE_ISO, is_functional: 1, is_temporal: 1 },

    // Geo / Admin / Origin
    PropDef { pid: 19, domain_mask: TYPE_PERSON, label: "place of birth", trigger_keywords: "born in|birthplace|native of", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 20, domain_mask: TYPE_PERSON, label: "place of death", trigger_keywords: "died in|place of death", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 27, domain_mask: TYPE_PERSON, label: "country of citizenship", trigger_keywords: "citizen|nationality|citizenship", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 0, is_temporal: 0 },
    PropDef { pid: 17, domain_mask: TYPE_PLACE | TYPE_ORG | TYPE_EVENT, label: "country", trigger_keywords: "country|nation|located in", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 36, domain_mask: TYPE_PLACE, label: "capital", trigger_keywords: "capital|seat of government", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 131, domain_mask: TYPE_PLACE | TYPE_EVENT, label: "administrative region", trigger_keywords: "located in|province|state|region|county", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 0, is_temporal: 0 },
    PropDef { pid: 30, domain_mask: TYPE_PLACE, label: "continent", trigger_keywords: "continent|europe|asia|africa|america|oceania", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 495, domain_mask: TYPE_WORK | TYPE_PRODUCT, label: "country of origin", trigger_keywords: "origin|originated|from", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 159, domain_mask: TYPE_ORG, label: "headquarters location", trigger_keywords: "headquartered|headquarters|based in", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 740, domain_mask: TYPE_ORG, label: "location of formation", trigger_keywords: "formed in|founded in", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 1, is_temporal: 0 },

    // Quantitative / Physical
    PropDef { pid: 1082, domain_mask: TYPE_PLACE, label: "population", trigger_keywords: "population|inhabitants|residents|people", range_kind: VAL_KIND_QTY, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 2046, domain_mask: TYPE_PLACE, label: "area", trigger_keywords: "area|square kilometers|square miles|sq km", range_kind: VAL_KIND_QTY, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 2044, domain_mask: TYPE_PLACE, label: "elevation", trigger_keywords: "elevation|altitude|above sea level|height", range_kind: VAL_KIND_QTY, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 2043, domain_mask: TYPE_PLACE | TYPE_PRODUCT, label: "length", trigger_keywords: "length|long|kilometers long|miles long", range_kind: VAL_KIND_QTY, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 2048, domain_mask: TYPE_PLACE | TYPE_PRODUCT, label: "height", trigger_keywords: "height|tall|meters tall", range_kind: VAL_KIND_QTY, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 2049, domain_mask: TYPE_PLACE | TYPE_PRODUCT, label: "width", trigger_keywords: "width|wide", range_kind: VAL_KIND_QTY, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 2067, domain_mask: TYPE_ASTRONOMY | TYPE_CHEMICAL | TYPE_PRODUCT, label: "mass", trigger_keywords: "mass|weight|kilograms|tons|atomic mass", range_kind: VAL_KIND_QTY, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 2050, domain_mask: TYPE_PRODUCT | TYPE_TAXON, label: "wingspan", trigger_keywords: "wingspan", range_kind: VAL_KIND_QTY, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 2120, domain_mask: TYPE_ASTRONOMY, label: "radius", trigger_keywords: "radius|diameter", range_kind: VAL_KIND_QTY, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 2146, domain_mask: TYPE_ASTRONOMY, label: "orbital period", trigger_keywords: "orbital period|orbit|days|years", range_kind: VAL_KIND_QTY, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 2233, domain_mask: TYPE_ASTRONOMY, label: "semi-major axis", trigger_keywords: "semi-major axis|distance from|au", range_kind: VAL_KIND_QTY, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 1101, domain_mask: TYPE_PLACE, label: "floors above ground", trigger_keywords: "floors|stories|storeys", range_kind: VAL_KIND_QTY, is_functional: 1, is_temporal: 0 },

    // Creative / Org / Relational
    PropDef { pid: 50, domain_mask: TYPE_WORK, label: "author", trigger_keywords: "author|written by|wrote", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 0, is_temporal: 0 },
    PropDef { pid: 57, domain_mask: TYPE_WORK, label: "director", trigger_keywords: "directed by|director", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 0, is_temporal: 0 },
    PropDef { pid: 175, domain_mask: TYPE_WORK, label: "performer", trigger_keywords: "performed by|performer|artist", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 0, is_temporal: 0 },
    PropDef { pid: 112, domain_mask: TYPE_ORG, label: "founded by", trigger_keywords: "founded by|founder|co-founder", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 0, is_temporal: 0 },
    PropDef { pid: 169, domain_mask: TYPE_ORG, label: "chief executive officer", trigger_keywords: "ceo|chief executive", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 0, is_temporal: 0 },
    PropDef { pid: 127, domain_mask: TYPE_ORG | TYPE_PLACE | TYPE_PRODUCT, label: "owned by", trigger_keywords: "owned by|owner|parent", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 0, is_temporal: 0 },
    PropDef { pid: 178, domain_mask: TYPE_PRODUCT | TYPE_WORK, label: "developer", trigger_keywords: "developed by|developer|created by", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 0, is_temporal: 0 },
    PropDef { pid: 123, domain_mask: TYPE_WORK, label: "publisher", trigger_keywords: "published by|publisher", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 0, is_temporal: 0 },
    PropDef { pid: 361, domain_mask: TYPE_PLACE | TYPE_ORG | TYPE_WORK | TYPE_ASTRONOMY, label: "part of", trigger_keywords: "part of|belongs to", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 0, is_temporal: 0 },
    PropDef { pid: 527, domain_mask: TYPE_PLACE | TYPE_ORG | TYPE_WORK | TYPE_CHEMICAL, label: "has part", trigger_keywords: "consists of|contains|includes", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 0, is_temporal: 0 },
    PropDef { pid: 106, domain_mask: TYPE_PERSON, label: "occupation", trigger_keywords: "occupation|profession|worked as", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 0, is_temporal: 0 },
    PropDef { pid: 166, domain_mask: TYPE_PERSON | TYPE_WORK, label: "award received", trigger_keywords: "award|prize|medal|nobel", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 0, is_temporal: 0 },
    PropDef { pid: 37, domain_mask: TYPE_PLACE | TYPE_ORG, label: "official language", trigger_keywords: "official language|spoken|language", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 0, is_temporal: 0 },
    PropDef { pid: 407, domain_mask: TYPE_WORK, label: "language of work", trigger_keywords: "written in|language", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 170, domain_mask: TYPE_WORK | TYPE_PRODUCT, label: "creator", trigger_keywords: "created by|creator|designed by", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 0, is_temporal: 0 },
    PropDef { pid: 61, domain_mask: TYPE_ASTRONOMY | TYPE_CHEMICAL | TYPE_PRODUCT, label: "discoverer or inventor", trigger_keywords: "discovered by|invented by|discoverer|inventor", range_kind: VAL_KIND_ENTITY_IDX, is_functional: 0, is_temporal: 0 },
    PropDef { pid: 246, domain_mask: TYPE_CHEMICAL, label: "element symbol", trigger_keywords: "symbol|chemical symbol", range_kind: VAL_KIND_STR, is_functional: 1, is_temporal: 0 },
    PropDef { pid: 1086, domain_mask: TYPE_CHEMICAL, label: "atomic number", trigger_keywords: "atomic number|protons", range_kind: VAL_KIND_QTY, is_functional: 1, is_temporal: 0 },
];

pub fn find_prop(pid: u32) -> Option<&'static PropDef> {
    CURATED_PROPERTIES.iter().find(|p| p.pid == pid)
}

pub fn prop_label_for_lang(p: &PropDef, lang: Lang) -> &'static str {
    if lang == Lang::En {
        return p.label;
    }
    match p.pid {
        569 => "doğum tarihi",
        570 => "ölüm tarihi",
        571 => "kuruluş tarihi",
        576 => "kapanış tarihi",
        580 => "başlangıç tarihi",
        582 => "bitiş tarihi",
        585 => "gerçekleşme tarihi",
        577 => "yayım tarihi",
        19 => "doğum yeri",
        20 => "ölüm yeri",
        27 => "vatandaşlık ülkesi",
        17 => "ülke",
        36 => "başkent",
        131 => "idari bölge",
        30 => "kıta",
        495 => "köken ülkesi",
        159 => "genel merkez",
        740 => "kurulduğu yer",
        1082 => "nüfus",
        2046 => "yüzölçümü",
        2044 => "rakım",
        2043 => "uzunluk",
        2048 => "yükseklik",
        2049 => "genişlik",
        2067 => "kütle",
        2050 => "kanat açıklığı",
        2120 => "yarıçap",
        2146 => "yörünge süresi",
        2233 => "yarı büyük eksen",
        1101 => "kat sayısı",
        50 => "yazar",
        57 => "yönetmen",
        175 => "icracı",
        112 => "kurucu",
        169 => "genel müdür",
        127 => "sahibi",
        178 => "geliştirici",
        123 => "yayıncı",
        361 => "parçası",
        527 => "içeriği",
        106 => "meslek",
        166 => "aldığı ödül",
        37 => "resmi dil",
        407 => "eserin dili",
        170 => "yaratıcı",
        61 => "kaşif veya mucit",
        246 => "element sembolü",
        1086 => "atom numarası",
        _ => p.label,
    }
}

pub fn prop_triggers_for_lang(p: &PropDef, lang: Lang) -> &'static str {
    if lang == Lang::En {
        return p.trigger_keywords;
    }
    match p.pid {
        569 => "doğdu|doğum|doğum tarihi",
        570 => "öldü|ölüm|vefat",
        571 => "kuruldu|açıldı|inşa edildi|kuruluş",
        576 => "kapatıldı|dağıldı|sona erdi",
        580 => "başladı|başlangıç",
        582 => "bitti|sona erdi|bitiş",
        585 => "gerçekleşti|yapıldı",
        577 => "yayımlandı|yayınlandı|çıktı",
        19 => "doğdu|doğum yeri",
        20 => "öldü|ölüm yeri",
        27 => "vatandaş|uyruk",
        17 => "ülke|bulunduğu ülke",
        36 => "başkent",
        131 => "il|eyalet|bölge|ilçe",
        30 => "kıta|avrupa|asya|afrika|amerika|okyanusya",
        495 => "köken|menşei",
        159 => "genel merkez|merkez",
        740 => "kurulduğu yer",
        1082 => "nüfus|kişi|yaşayan",
        2046 => "yüzölçümü|alan|km2|kilometrekare",
        2044 => "rakım|yükseklik|deniz seviyesi",
        2043 => "uzunluk|uzun|kilometre",
        2048 => "yükseklik|yüksek|metre",
        2049 => "genişlik|geniş",
        2067 => "kütle|ağırlık|kilogram|ton",
        2050 => "kanat açıklığı",
        2120 => "yarıçap|çap",
        2146 => "yörünge süresi|yörünge",
        2233 => "yarı büyük eksen",
        1101 => "kat|kat sayısı",
        50 => "yazar|yazdı",
        57 => "yönetmen|yönetti",
        175 => "icracı|sanatçı",
        112 => "kurucu|kurdu",
        169 => "genel müdür|ceo",
        127 => "sahibi|çatı kuruluş",
        178 => "geliştirici|geliştirdi",
        123 => "yayıncı|yayımladı",
        361 => "parçası|ait",
        527 => "içerir|parçaları",
        106 => "meslek|görev",
        166 => "ödül|madalya|nobel",
        37 => "resmi dil|dil",
        407 => "dili|yazıldığı dil",
        170 => "yaratıcı|tasarımcı",
        61 => "kaşif|mucit|keşfetti",
        246 => "sembol|element sembolü",
        1086 => "atom numarası|proton",
        _ => p.trigger_keywords,
    }
}

/// Map common Wikidata `P31` instance-of QIDs or explicit `entity_type` string labels to `type_mask`.
pub fn map_type_from_str(s: &str) -> u32 {
    match s.trim().to_ascii_lowercase().as_str() {
        "person" | "human" | "q5" | "q483501" | "q82955" | "q36180" => TYPE_PERSON,
        "city" | "q515" | "q486972" | "q1549591" | "q5119" | "q3957" | "q532" => {
            TYPE_PLACE | SUBTYPE_CITY
        }
        "country" | "q6256" | "q3624078" | "q7275" => TYPE_PLACE | SUBTYPE_COUNTRY,
        "continent" | "q5107" => TYPE_PLACE | SUBTYPE_CONTINENT,
        "building" | "structure" | "q41176" | "q12280" => TYPE_PLACE | SUBTYPE_STRUCTURE,
        "river" | "mountain" | "q4022" | "q8502" | "q23442" | "q165" | "q23397" => {
            TYPE_PLACE | SUBTYPE_NATURAL_GEO
        }
        "place" | "q82794" => TYPE_PLACE,
        "org" | "organization" | "institution" | "university" | "company" | "q43229"
        | "q3918" | "q4830453" | "q783794" | "q215380" | "q7278" => TYPE_ORG,
        "work" | "book" | "film" | "novel" | "album" | "painting" | "q571" | "q11424"
        | "q7725634" | "q482994" | "q134556" | "q7889" => TYPE_WORK,
        "event" | "war" | "battle" | "expedition" | "q1190554" | "q198" | "q178561" => TYPE_EVENT,
        "taxon" | "species" | "q16521" | "q7432" => TYPE_TAXON,
        "chemical" | "element" | "compound" | "q11344" | "q11173" => TYPE_CHEMICAL,
        "astronomy" | "celestialbody" | "planet" | "star" | "moon" | "q634" | "q523" | "q2537" => {
            TYPE_ASTRONOMY
        }
        "language" | "q34770" | "q33742" => TYPE_LANGUAGE,
        "award" | "prize" | "q618779" | "q7191" => TYPE_AWARD,
        "sport_team" | "q476028" => TYPE_SPORT_TEAM,
        "product" | "software" | "vehicle" | "q2424752" | "q7397" | "q17155032" => TYPE_PRODUCT,
        _ => 0,
    }
}

/// Map Wikidata unit URI/QID or unit symbol to `lexq-core::units` `unit_id`.
pub fn map_wikidata_unit_id(raw: &str) -> u16 {
    let trimmed = raw.trim();
    let tail = trimmed.rsplit('/').next().unwrap_or(trimmed);
    match tail {
        "1" | "" | "Q199" => 0,
        "Q11570" => 1,   // kg
        "Q41803" => 2,   // g
        "Q191118" => 3,  // tonne
        "Q11573" => 10,  // m
        "Q828224" => 11, // km
        "Q174728" => 12, // cm
        "Q174789" => 13, // mm
        "Q253276" => 14, // mi
        "Q3710" => 15,   // ft
        "Q1811" => 19,   // AU
        "Q531" => 20,    // ly
        "Q12129" => 21,  // pc
        "Q25343" => 25,  // m^2
        "Q712226" => 26, // km^2
        "Q35852" => 27,  // ha
        "Q2489298" => 29, // cm^2
        "Q25517" => 30,  // m^3
        "Q11582" => 31,  // L
        "Q2332346" => 32, // mL
        "Q1022113" => 35, // cm^3
        "Q11574" => 40,  // s
        "Q7727" => 41,   // min
        "Q25235" => 42,  // hour
        "Q573" => 43,    // day
        "Q577" => 44,    // year
        "Q182429" => 45, // m/s
        "Q180154" => 46, // km/h
        "Q128822" => 48, // knots
        "Q44395" => 50,  // Pa
        "Q212924" => 52, // bar
        "Q2072578" => 53, // atm
        "Q626299" => 54, // psi
        "Q25269" => 55,  // J
        "Q25236" => 60,  // W
        "Q21061369" => 61, // kW
        "Q11579" => 63,  // K
        "Q25267" => 64,  // degC
        "Q42289" => 65,  // degF
        "Q47083" => 70,  // Ω
        "Q25406" => 74,  // A
        "Q41509" => 78,  // mol
        "Q83216" => 80,  // cd
        "Q39369" => 81,  // Hz
        "Q25250" => 85,  // V
        other => parse_unit(other).map(|u| u.id).unwrap_or(0),
    }
}
