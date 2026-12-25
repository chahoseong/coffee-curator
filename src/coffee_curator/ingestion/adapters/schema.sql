CREATE SCHEMA IF NOT EXISTS coffee_curator;

CREATE TABLE IF NOT EXISTS coffee_curator.roasteries (
    company text PRIMARY KEY,
    name text NOT NULL
);

CREATE TABLE IF NOT EXISTS coffee_curator.coffee_products (
    product_no bigint NOT NULL,
    code text NOT NULL,
    company text NOT NULL REFERENCES coffee_curator.roasteries,
    name text NOT NULL,
    category text NOT NULL,
    is_decaffeinated boolean,
    cup_notes text[],
    acidity smallint CHECK (acidity BETWEEN 1 AND 5),
    body smallint CHECK (body BETWEEN 1 AND 5),
    fermentation smallint CHECK (fermentation BETWEEN 1 AND 5),
    roast_level text,
    agtron_number numeric CHECK (agtron_number >= 0),
    headline text[],
    description text[],
    story text[],
    snapshot_id text NOT NULL,
    source_path text NOT NULL,
    source_index integer NOT NULL CHECK (source_index >= 0),
    source_url text NOT NULL,
    page_url text NOT NULL,
    PRIMARY KEY (product_no, code),
    UNIQUE (source_path, source_index)
);

CREATE TABLE IF NOT EXISTS coffee_curator.coffee_components (
    product_no bigint NOT NULL,
    code text NOT NULL,
    position integer NOT NULL CHECK (position > 0),
    composition_text text,
    country text,
    region text,
    farm text,
    processing_station text,
    altitude text,
    varieties text[],
    processing_method text,
    ratio numeric CHECK (ratio BETWEEN 0 AND 100),
    PRIMARY KEY (product_no, code, position),
    FOREIGN KEY (product_no, code) REFERENCES coffee_curator.coffee_products
);
