-- Stage 5: Chinook sample database schema for PostgreSQL 16.
-- All 11 tables use lowercase names to match the Python loader and query layer.
-- Idempotent: CREATE TABLE IF NOT EXISTS throughout.
-- Run via apply_db_scripts.sh on existing volumes, or automatically on a fresh volume.

-- ── artist ────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS artist (
    artistid   SERIAL       PRIMARY KEY,
    name       VARCHAR(120)
);

-- ── genre ─────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS genre (
    genreid    SERIAL       PRIMARY KEY,
    name       VARCHAR(120)
);

-- ── mediatype ─────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS mediatype (
    mediatypeid SERIAL      PRIMARY KEY,
    name        VARCHAR(120)
);

-- ── employee (self-referencing FK on reportsto) ───────────────────────────────
CREATE TABLE IF NOT EXISTS employee (
    employeeid  SERIAL       PRIMARY KEY,
    lastname    VARCHAR(20)  NOT NULL,
    firstname   VARCHAR(20)  NOT NULL,
    title       VARCHAR(30),
    reportsto   INTEGER      REFERENCES employee (employeeid),
    birthdate   TIMESTAMP,
    hiredate    TIMESTAMP,
    address     VARCHAR(70),
    city        VARCHAR(40),
    state       VARCHAR(40),
    country     VARCHAR(40),
    postalcode  VARCHAR(10),
    phone       VARCHAR(24),
    fax         VARCHAR(24),
    email       VARCHAR(60)
);

-- ── album ─────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS album (
    albumid     SERIAL        PRIMARY KEY,
    title       VARCHAR(160)  NOT NULL,
    artistid    INTEGER       NOT NULL REFERENCES artist (artistid)
);

-- ── track ─────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS track (
    trackid      SERIAL        PRIMARY KEY,
    name         VARCHAR(200)  NOT NULL,
    albumid      INTEGER       REFERENCES album (albumid),
    mediatypeid  INTEGER       NOT NULL REFERENCES mediatype (mediatypeid),
    genreid      INTEGER       REFERENCES genre (genreid),
    composer     VARCHAR(220),
    milliseconds INTEGER       NOT NULL,
    bytes        INTEGER,
    unitprice    NUMERIC(10,2) NOT NULL
);

-- ── playlist ──────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS playlist (
    playlistid  SERIAL       PRIMARY KEY,
    name        VARCHAR(120)
);

-- ── playlisttrack ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS playlisttrack (
    playlistid  INTEGER NOT NULL REFERENCES playlist (playlistid),
    trackid     INTEGER NOT NULL REFERENCES track (trackid),
    PRIMARY KEY (playlistid, trackid)
);

-- ── customer ──────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS customer (
    customerid   SERIAL        PRIMARY KEY,
    firstname    VARCHAR(40)   NOT NULL,
    lastname     VARCHAR(20)   NOT NULL,
    company      VARCHAR(80),
    address      VARCHAR(70),
    city         VARCHAR(40),
    state        VARCHAR(40),
    country      VARCHAR(40),
    postalcode   VARCHAR(10),
    phone        VARCHAR(24),
    fax          VARCHAR(24),
    email        VARCHAR(60)   NOT NULL,
    supportrepid INTEGER       REFERENCES employee (employeeid)
);

-- ── invoice ───────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS invoice (
    invoiceid          SERIAL        PRIMARY KEY,
    customerid         INTEGER       NOT NULL REFERENCES customer (customerid),
    invoicedate        TIMESTAMP     NOT NULL,
    billingaddress     VARCHAR(70),
    billingcity        VARCHAR(40),
    billingstate       VARCHAR(40),
    billingcountry     VARCHAR(40),
    billingpostalcode  VARCHAR(10),
    total              NUMERIC(10,2) NOT NULL
);

-- ── invoiceline ───────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS invoiceline (
    invoicelineid  SERIAL        PRIMARY KEY,
    invoiceid      INTEGER       NOT NULL REFERENCES invoice (invoiceid),
    trackid        INTEGER       NOT NULL REFERENCES track (trackid),
    unitprice      NUMERIC(10,2) NOT NULL,
    quantity       INTEGER       NOT NULL
);

-- ── indexes for common join columns ──────────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_album_artistid      ON album        (artistid);
CREATE INDEX IF NOT EXISTS idx_track_albumid       ON track        (albumid);
CREATE INDEX IF NOT EXISTS idx_track_genreid       ON track        (genreid);
CREATE INDEX IF NOT EXISTS idx_track_mediatypeid   ON track        (mediatypeid);
CREATE INDEX IF NOT EXISTS idx_playlisttrack_track ON playlisttrack (trackid);
CREATE INDEX IF NOT EXISTS idx_customer_supportrep ON customer      (supportrepid);
CREATE INDEX IF NOT EXISTS idx_invoice_customerid  ON invoice       (customerid);
CREATE INDEX IF NOT EXISTS idx_invoiceline_invoice ON invoiceline   (invoiceid);
CREATE INDEX IF NOT EXISTS idx_invoiceline_track   ON invoiceline   (trackid);
