// Cache-bust the data fetch with the same ?v= build tag the pipeline
// stamps onto this script's own <script> tag in index.html (via
// bump_asset_version). Captured at parse time — document.currentScript
// is only valid while the script is executing synchronously.
var DATA_VERSION = (function () {
  try {
    var src = (document.currentScript && document.currentScript.src) || '';
    var m = src.match(/[?&]v=([\w-]+)/);
    return m ? m[1] : '';
  } catch (e) {
    return '';
  }
})();

const DataStore = {
  rs: {},

  active: function () {
    return this.rs;
  },

  // Free Agents filter. data/free_agents.json is built locally by
  // scripts/builders/build_free_agents.py (FanGraphs tracker + the released
  // and elected-FA lists) and committed by hand, so it moves without a
  // pipeline stamp: fetch with no-cache instead of the ?v= tag. Loaded with
  // the tables chunk (the free-agent hitter correction below needs it on
  // every page). On failure the set stays null and the
  // promise rejects; the caller resets the control rather than showing
  // every player under a "Free Agents" label.
  freeAgentIds: null,
  freeAgentNotFa: null,
  freeAgentInfo: null,

  // Free-agent hitter correction. A hitter who reached free agency comes in
  // under his one-season projection, so hpWAR Full and hpWAR (the total) read
  // lower for every hitter on data/free_agents.json. The shipped rows hold the
  // UNCORRECTED values and metadata.hpwarMeta.faHitAdj holds the size (WAR per
  // 600 PA, scripts/builders/build_hpwar.py FA_HIT_WOBA); it is applied here,
  // once, when the hitter rows load, so a change to the list needs no pipeline
  // run. The 3 and 5 year values do not take it. An artifact with no faHitAdj
  // already has the correction in its rows, so nothing is applied.
  applyFreeAgentHitterAdj: function () {
    var adj = this.rs.metadata && this.rs.metadata.hpwarMeta && this.rs.metadata.hpwarMeta.faHitAdj;
    var ids = this.freeAgentIds, rows = this.rs.hitterData;
    if (typeof adj !== 'number' || !ids || !rows) return 0;
    var n = 0;
    for (var i = 0; i < rows.length; i++) {
      var r = rows[i];
      if (r._faAdj != null || ids[r.mlbId] !== true || r.hpWAR_unit == null) continue;
      // A player shown on the tab by hand who is NOT a free agent (LOCKOUT_LIMBO
      // in build_free_agents.py, source 'dfa-limbo') takes no correction.
      if (this.freeAgentNotFa && this.freeAgentNotFa[r.mlbId]) continue;
      if (r.hpWAR != null) r.hpWAR = Math.round((r.hpWAR + adj) * 100) / 100;
      if (r.hpWARtot != null && r.hpWAR_pt != null) r.hpWARtot = Math.round((r.hpWARtot + adj * r.hpWAR_pt / 600) * 100) / 100;
      r._faAdj = adj;
      n++;
    }
    return n;
  },

  // Hand splits (pipeline/splits.py): the vs-L / vs-R values of the columns the
  // site cannot rebuild from microData (wRC+, BB+, SD+, CT+, Process+, bat
  // tracking). Loaded the first time vs Hand is used; Aggregator reads
  // window.HAND_SPLITS. On failure the promise rejects and the caller keeps
  // the split columns blank, never the season values.
  handSplits: null,
  _splitsPromise: null,
  loadHandSplits: function () {
    var self = this;
    if (this._splitsPromise) return this._splitsPromise;
    this._splitsPromise = this._fetchGz('splits.json.gz').then(function (d) {
      self.handSplits = d || {};
      window.HAND_SPLITS = self.handSplits;
      return self.handSplits;
    }).catch(function (e) {
      self._splitsPromise = null;
      throw e;
    });
    return this._splitsPromise;
  },
  // AAA Free Agents tabs: data/aaa_free_agents.json, built locally from the
  // offseason sheet and the Triple-A pools (scripts/builders/build_aaa_free_agents.py)
  // and committed by hand, so it also loads with no-cache. Rows are final:
  // values and Triple-A percentiles come from the builder, nothing is
  // re-aggregated here. `_noPage` stops the name link (no player page data).
  // The Rule 5 tabs (2026-11-30) are the same kind of list from the same
  // builder: data/rule5_eligible.json. STATIC_LISTS maps the DataStore key
  // (app.js STATIC_LIST_OF) to its file.
  aaaFreeAgents: null,
  rule5: null,
  // Rule 5 Misc tabs (2026-12-04): the same players' rows below Triple-A, on the
  // Florida State League ruler (scripts/builders/build_rule5_misc.py).
  rule5Misc: null,
  STATIC_LISTS: { aaaFreeAgents: 'data/aaa_free_agents.json', rule5: 'data/rule5_eligible.json',
                  rule5Misc: 'data/rule5_misc.json' },
  _staticListPromise: {},
  loadStaticList: function (key) {
    var self = this;
    var url = this.STATIC_LISTS[key];
    if (!url) return Promise.reject(new Error('no static list named ' + key));
    if (this._staticListPromise[key]) return this._staticListPromise[key];
    this._staticListPromise[key] = fetch(url, { cache: 'no-cache' }).then(function (resp) {
      if (!resp.ok) throw new Error(url + ' fetch failed: HTTP ' + resp.status);
      return resp.json();
    }).then(function (d) {
      ['pitchers', 'hitters'].forEach(function (k) { (d[k] || []).forEach(function (r) { r._noPage = true; }); });
      self[key] = d;
      return d;
    }).catch(function (e) {
      delete self._staticListPromise[key];
      throw e;
    });
    return this._staticListPromise[key];
  },
  _faPromise: null,
  loadFreeAgents: function () {
    var self = this;
    if (this._faPromise) return this._faPromise;
    this._faPromise = fetch('data/free_agents.json', { cache: 'no-cache' }).then(function (resp) {
      if (!resp.ok) throw new Error('Free-agent list fetch failed: HTTP ' + resp.status);
      return resp.json();
    }).then(function (d) {
      var ids = {}, info = {}, notFa = {};
      (d.players || []).forEach(function (p) {
        ids[p.mlbId] = true;
        if ((p.sources || []).indexOf('dfa-limbo') !== -1) notFa[p.mlbId] = true;
        info[p.mlbId] = { age: p.age, sources: p.sources || [], fgStatus: p.fgStatus || null, role: p.role || null };
      });
      self.freeAgentIds = ids;
      self.freeAgentNotFa = notFa;
      // Per-player age (in ageSeason) and list sources, for the hidden Free
      // Agents tabs (app.js FA_TABS).
      self.freeAgentInfo = info;
      self.freeAgentAgeSeason = d.ageSeason || null;
      self.freeAgentsAsOf = d.generatedAt || '';
      return ids;
    }).catch(function (e) {
      self._faPromise = null;
      throw e;
    });
    return this._faPromise;
  },

  /**
   * Fetch the gzipped payload and inflate it in the browser.
   *
   * The data used to be a ~100 MB `window.RS_DATA = {...}` inline script
   * (over GitHub's 100 MB file wall, slow to download). It now ships as
   * staged gzip chunks (data_core / data_tables / data_heavy .json.gz,
   * 2026-08-03 split; the old combined data_embedded.json.gz is gone) and
   * is inflated here via the native DecompressionStream. Returns a
   * Promise — app.js already chains .then()/.catch() on this, so the
   * async path needs no caller
   * changes; a fetch/inflate failure routes to app.js's existing
   * "Error loading data. Please refresh." handler.
   */
  // Two-stage load (2026-07-29). data_core.json.gz carries the leaderboard
  // tables + metadata (~5 MB gz) and renders the first table in well under a
  // second; data_heavy.json.gz (microData + hitter details + swing locations,
  // ~18 MB gz) prefetches in the background immediately after and powers
  // client-side filters and hitter pages. Consumers that need heavy data
  // gate on DataStore.heavyReady / DataStore.whenHeavy(cb) — with the
  // prefetch starting at once, those gates only bite in the first seconds.
  // Pitch details left this chunk on 2026-08-03 and are fetched per pitcher
  // via ensurePitchDetails; see the note above _shardPromises.
  heavyReady: false,
  _heavyCallbacks: [],
  // Set when data_heavy fails. Nothing retries it, so the page then has no
  // micro data for good, and whoever queued on whenHeavy() never runs. Those
  // consumers register here to tell the visitor (scripts/audits/
  // SITE_LOAD_STATES.md). Until 2026-11-29 the failure was a console line only.
  heavyFailed: false,
  _heavyFailCallbacks: [],
  whenHeavyFails: function (cb) {
    if (this.heavyFailed) { cb(); return; }
    this._heavyFailCallbacks.push(cb);
  },

  whenHeavy: function (cb) {
    if (this.heavyReady) { cb(); return; }
    this._heavyCallbacks.push(cb);
  },

  // data_tables (pitchData / hitterData / hitterPitchData) landed here on
  // 2026-08-03. Consumers outside the pitcher-stats tab gate on this the same
  // way heavy consumers gate on whenHeavy. heavyReady implies tablesReady, so
  // anything already gated on heavy needs no change.
  tablesReady: false,
  _tablesCallbacks: [],

  whenTables: function (cb) {
    if (this.tablesReady) { cb(); return; }
    this._tablesCallbacks.push(cb);
  },

  // Set when data_tables fails. Nothing retries it, so every tab but Pitcher
  // Stats has no rows for good, and a refresh() that queued on whenTables()
  // never runs. Until 2026-11-29 that was a console line only: the Hitters tab
  // sat on the previous tab's rows with no message (SITE_LOAD_STATES.md, L3).
  // data_heavy still loads after it, so heavyReady does NOT imply tablesReady
  // on this path.
  tablesFailed: false,
  _tablesFailCallbacks: [],
  whenTablesFail: function (cb) {
    if (this.tablesFailed) { cb(); return; }
    this._tablesFailCallbacks.push(cb);
  },

  // Pitch details are sharded one file per pitcher (2026-08-03) rather than
  // riding in data_heavy, where they were 18.6 MB gz / 120.6 MB of JSON that
  // every visitor parsed to read at most a handful of pitchers. Each shard is
  // ~10 KB. window.PITCH_DETAILS keeps the same {'Name|TEAM': [...]} shape, so
  // every existing read site works untouched — callers just have to await
  // ensurePitchDetails first. Keyed by in-flight Promise so two overlapping
  // asks for the same pitcher share one request.
  _shardPromises: {},

  hasPitchDetails: function (key) {
    var idx = (this.metadata && this.metadata.pitchDetailsIndex) || {};
    return Object.prototype.hasOwnProperty.call(idx, key);
  },

  /**
   * Load pitch-detail shards for one or more 'Name|TEAM' keys.
   * @param {string|string[]} keys
   * @returns {Promise} resolves once window.PITCH_DETAILS has every key that
   *   exists in the index; unknown keys resolve without erroring (the caller's
   *   existing "no data" path handles them, same as a missing dict entry did).
   */
  ensurePitchDetails: function (keys) {
    var self = this;
    if (!Array.isArray(keys)) keys = [keys];
    var idx = (this.metadata && this.metadata.pitchDetailsIndex) || {};
    return Promise.all(keys.map(function (key) {
      if (self.rs.pitchDetails[key]) return Promise.resolve();
      var shardId = idx[key];
      if (!shardId) return Promise.resolve();
      if (self._shardPromises[key]) return self._shardPromises[key];
      var p = self._fetchGz('pitchdetails/' + shardId + '.json.gz')
        .then(function (pitches) {
          self.rs.pitchDetails[key] = pitches;
        })
        .catch(function (e) {
          // Leave the key absent so the caller's no-data path renders, and
          // drop the memo so a later open can retry.
          console.error('Pitch detail shard failed for ' + key + ':', e);
          delete self._shardPromises[key];
        });
      self._shardPromises[key] = p;
      return p;
    })).then(function () { self.updateGlobals(); });
  },

  /**
   * Warm the shard cache for keys the user is likely to click next, so opening
   * a player page costs no network. Sharding otherwise turns a formerly
   * in-memory lookup into a 175-800 ms stall on every open, which is worse
   * than the payload win is good — browsing players is the main thing people
   * do here. Fire-and-forget and low priority: this must never compete with
   * data_core/data_heavy or with an ensurePitchDetails the user is waiting on.
   * @param {string[]} keys
   */
  prefetchPitchDetails: function (keys) {
    var self = this;
    var idx = (this.metadata && this.metadata.pitchDetailsIndex) || {};
    var todo = keys.filter(function (k) {
      return k && idx[k] && !self.rs.pitchDetails[k] && !self._shardPromises[k];
    });
    if (!todo.length) return;
    var run = function () {
      todo.forEach(function (key) {
        if (self.rs.pitchDetails[key] || self._shardPromises[key]) return;
        var p = self._fetchGz('pitchdetails/' + idx[key] + '.json.gz', 'low')
          .then(function (pitches) { self.rs.pitchDetails[key] = pitches; })
          .catch(function () { delete self._shardPromises[key]; });
        self._shardPromises[key] = p;
      });
    };
    // Idle so a prefetch never delays first paint or the heavy prefetch.
    if (typeof requestIdleCallback === 'function') requestIdleCallback(run, { timeout: 2000 });
    else setTimeout(run, 300);
  },

  // vercel.json serves these .gz files with `Content-Encoding: gzip`, so the
  // browser inflates them in the network stack and we parse the stream
  // straight into objects. The old path inflated via DecompressionStream and
  // built the whole payload as one JS string before JSON.parse ever started —
  // 33 MB of string for data_core alone. Measured roughly half the blocking
  // time, plus it stops the allocation churn that string caused.
  //
  // A local dev server (python http.server) sets no such header and hands
  // back the raw .gz, and a lost CDN header would do the same, so sniff the
  // gzip magic bytes and inflate in JS when needed. Sniffing rather than
  // reading Content-Encoding is deliberate: browsers strip that header once
  // they have decoded, so it is not a usable signal, and guessing wrong
  // breaks every payload on the site.
  _fetchGz: function (name, priority) {
    var url = 'data/' + name + (DATA_VERSION ? ('?v=' + DATA_VERSION) : '');
    var opts = priority ? { priority: priority } : undefined;
    return fetch(url, opts).then(function (resp) {
      if (!resp.ok) throw new Error('Data fetch failed: HTTP ' + resp.status + ' (' + name + ')');
      if (!resp.body) throw new Error('Data fetch returned no body stream (' + name + ')');
      var reader = resp.body.getReader();
      return reader.read().then(function (first) {
        var head = first.value;
        var isRawGzip = !!(head && head.length > 1 && head[0] === 0x1f && head[1] === 0x8b);
        if (isRawGzip && typeof DecompressionStream === 'undefined') {
          reader.cancel();
          throw new Error(
            'This browser does not support gzip DecompressionStream. ' +
            'Please use a current version of Chrome, Firefox, Safari, or Edge.');
        }
        // Re-head the stream: the sniffed chunk goes back on the front, the
        // rest is pulled from the same reader, so nothing is buffered twice.
        var stream = new ReadableStream({
          start: function (c) {
            if (head) c.enqueue(head);
            if (first.done) c.close();
          },
          pull: function (c) {
            return reader.read().then(function (r) {
              if (r.done) c.close(); else c.enqueue(r.value);
            });
          },
          cancel: function (reason) { return reader.cancel(reason); }
        });
        var body = isRawGzip
          ? stream.pipeThrough(new DecompressionStream('gzip'))
          : stream;
        return new Response(body).json();
      });
    });
  },

  load: function () {
    var self = this;
    // No upfront DecompressionStream guard: _fetchGz only needs it when the
    // response arrives still gzipped, and it raises the same error there.
    return this._fetchGz('data_core.json.gz').then(function (rd) {
      self.rs = {
        pitcherData: rd.pitcherData || [],
        pitchData: [],
        hitterData: [],
        hitterPitchData: [],
        metadata: rd.metadata || {},
        microData: null,
        pitchDetails: {},
        hitterPitchDetails: {},
        hitterSwingLocations: {},
      };
      self.updateGlobals();
      // Wait for idle before starting the background chunks. They are async,
      // but their JSON.parse is not: firing this immediately landed the
      // 26.6 MB data_tables parse in the middle of the first render and
      // pushed first paint out by ~800 ms. Idle means "after the first table
      // is on screen", which is the whole point of splitting the payload.
      if (typeof requestIdleCallback === 'function') {
        requestIdleCallback(function () { self._loadTables(); }, { timeout: 3000 });
      } else {
        setTimeout(function () { self._loadTables(); }, 0);
      }
    });
  },

  // data_tables then data_heavy, in that order and not in parallel. Tables are
  // needed sooner and are a quarter the size, so they must not queue behind
  // heavy; chaining also keeps the invariant that heavyReady implies
  // tablesReady, which is what lets every existing whenHeavy() gate stay
  // correct without knowing tables exist.
  _loadTables: function () {
    var self = this;
    // The free-agent list loads beside the tables, so the hitter rows are
    // corrected before any view reads them. If the list fails, the rows stay
    // uncorrected and the console says so.
    var fa = this.loadFreeAgents().catch(function (e) {
      console.error('Free-agent list failed to load; free-agent hitters show the uncorrected hpWAR:', e);
    });
    Promise.all([this._fetchGz('data_tables.json.gz'), fa]).then(function (both) {
      var rd = both[0];
      self.rs.pitchData = rd.pitchData || [];
      self.rs.hitterData = rd.hitterData || [];
      self.rs.hitterPitchData = rd.hitterPitchData || [];
      self.applyFreeAgentHitterAdj();
      self.updateGlobals();
      self.tablesReady = true;
      var cbs = self._tablesCallbacks; self._tablesCallbacks = [];
      cbs.forEach(function (cb) { try { cb(); } catch (e) { console.error(e); } });
    }).catch(function (e) {
      // Pitcher stats still work; the other tabs stay in their loading state.
      console.error('Tables chunk failed to load:', e);
      self.tablesFailed = true;
      var fcbs = self._tablesFailCallbacks; self._tablesFailCallbacks = [];
      fcbs.forEach(function (cb) { try { cb(); } catch (e2) { console.error(e2); } });
    }).then(function () { self._loadHeavy(); });
  },

  _loadHeavy: function () {
    var self = this;
    this._fetchGz('data_heavy.json.gz').then(function (rd) {
      self.rs.microData = rd.microData || null;
      self.rs.hitterPitchDetails = rd.hitterPitchDetails || {};
      self.rs.hitterSwingLocations = rd.hitterSwingLocations || {};
      self.updateGlobals();
      self.heavyReady = true;
      var cbs = self._heavyCallbacks; self._heavyCallbacks = [];
      cbs.forEach(function (cb) { try { cb(); } catch (e) { console.error(e); } });
    }).catch(function (e) {
      // Filters/player pages stay in their degraded state; leaderboards work.
      console.error('Heavy data chunk failed to load:', e);
      self.heavyFailed = true;
      var fcbs = self._heavyFailCallbacks; self._heavyFailCallbacks = [];
      fcbs.forEach(function (cb) { try { cb(); } catch (e2) { console.error(e2); } });
    });
  },

  updateGlobals: function () {
    const d = this.rs;
    window.PITCHER_DATA = d.pitcherData;
    window.PITCH_DATA = d.pitchData;
    window.HITTER_DATA = d.hitterData;
    window.HITTER_PITCH_LB = d.hitterPitchData;
    window.METADATA = d.metadata;
    window.MICRO_DATA = d.microData;
    window.PITCH_DETAILS = d.pitchDetails;
    window.HITTER_PITCH_DETAILS = d.hitterPitchDetails;
    window.HITTER_SWING_LOCATIONS = d.hitterSwingLocations;

    this.metadata = d.metadata;
    this.pitcherData = d.pitcherData;
    this.pitchData = d.pitchData;
    this.hitterData = d.hitterData;
    this.hitterPitchData = d.hitterPitchData;
  },

  /**
   * Smart filter: uses Aggregator when date/hand filters are active,
   * otherwise falls back to pre-aggregated data.
   * @param {'pitcher'|'pitch'|'hitter'|'hitterPitch'} tab - Data source tab.
   * @param {FilterState} filters - Current filter state.
   * @returns {(PitcherRow|PitchRow|HitterRow)[]} Filtered row array.
   */
  getFilteredDataV2: function (tab, filters) {
    if (filters.viewMode === 'team') {
      // Team aggregation requires micro data; the toggle is hidden when the
      // Aggregator failed to load, so this is just a safety net.
      return Aggregator.loaded ? Aggregator.aggregate(tab, filters) : [];
    }
    if (Aggregator.needsReaggregation(filters)) {
      return Aggregator.aggregate(tab, filters);
    }
    return this.getFilteredData(tab, filters);
  },

  /**
   * Filter pre-aggregated data based on current filters.
   * @param {'pitcher'|'pitch'|'hitter'|'hitterPitch'} tab - Data source tab.
   * @param {FilterState} filters - Current filter state (pitchTypes is always an array).
   * @returns {(PitcherRow|PitchRow|HitterRow)[]} Filtered row array.
   */
  getFilteredData: function (tab, filters) {
    const d = this.rs;
    let source;
    if (tab === 'pitch') source = d.pitchData;
    else if (tab === 'pitcher') source = d.pitcherData;
    else if (tab === 'hitter') source = d.hitterData;
    else if (tab === 'hitterPitch') source = d.hitterPitchData;
    if (!source) return [];

    const isHitter = (tab === 'hitter' || tab === 'hitterPitch');
    const hasPitchType = (tab === 'pitch' || tab === 'hitterPitch');
    const selectedPitchTypes = filters.pitchTypes; // always array

    const rocTeamsArr = (this.metadata && this.metadata.rocTeams) || [];
    var rocTeamSet = {};
    for (var ri = 0; ri < rocTeamsArr.length; ri++) rocTeamSet[rocTeamsArr[ri]] = true;
    // Team games for per-team qualifying thresholds. Falling back to {} here
    // meant a threshold of zero, so every pitcher passed while the control
    // still read "Qualified" — wrong, and wrong in a way that looks like the
    // filter is broken rather than still loading. metadata.teamGames ships
    // with data_core and matches Aggregator.getTeamGamesPlayed() exactly, so
    // qualification is right from the first table; the Aggregator still wins
    // once loaded because it honours an active date range.
    var _teamGames = (filters.minIp === 'Q' || filters.minCount === 'Q')
      ? (Aggregator.loaded
          ? Aggregator.getTeamGamesPlayed()
          : ((this.metadata && this.metadata.teamGames) || {}))
      : {};

    // Multi-team support: "All Teams" hides the per-team rows of multi-team
    // players and shows the 2TM/3TM row in their place.
    var playerKey = Utils.playerKey;
    var isCombinedTeam = Utils.isCombinedTeam;
    var combinedByPlayer = {};
    for (var di2 = 0; di2 < source.length; di2++) {
      var drow = source[di2];
      if (isCombinedTeam(drow.team) && (drow.pitcher || drow.hitter)) {
        combinedByPlayer[playerKey(drow)] = drow;
      }
    }
    // Qualification itself is answered by the one shared helper, so this path
    // and the Aggregator cannot drift apart. Before 2026-08-19 they disagreed
    // on 16 MLB players, because this path fed the combined LABEL to the
    // team-games map: "2TM" resolved to 144 games, "3TM" to 109, and "4TM" to
    // nothing at all, which zeroed the threshold.
    var qualCtx = (filters.minIp === 'Q' || filters.minCount === 'Q')
      ? Utils.buildQualContext(source, _teamGames, function (t) { return !!rocTeamSet[t]; })
      : null;
    return source.filter(function (row) {
      // Hide ROC players unless user explicitly selected their team
      if (rocTeamSet[row.team] && filters.team !== row.team) return false;
      // Multi-team: "All Teams" view shows only the combined row for multi-team players.
      // Specific-team view shows only per-team rows (combined row hidden).
      var pkey = playerKey(row);
      var isCombinedRow = isCombinedTeam(row.team);
      if (filters.team === 'all') {
        if (combinedByPlayer[pkey] && !isCombinedRow) return false;
      } else {
        if (isCombinedRow) return false;
      }
      if (filters.team !== 'all' && row.team !== filters.team) return false;

      // Throws filter applies to pitchers; stands filter applies to hitters (same dropdown)
      if (filters.throws !== 'all') {
        if (isHitter) {
          if (row.stands !== filters.throws) return false;
        } else {
          if (row.throws !== filters.throws) return false;
        }
      }

      // SP/RP role filter (pitcher tabs only)
      if (filters.role && filters.role !== 'all' && !isHitter) {
        let g = row.g, gs = row.gs;
        // For pitch-level rows without G/GS, look up from pitcher role cache
        if (g == null && row.pitcher) {
          if (!DataStore._roleCache) {
            DataStore._roleCache = {};
            const pData = DataStore.rs.pitcherData || [];
            for (let pi = 0; pi < pData.length; pi++) {
              const rk = pData[pi].pitcher + '|' + pData[pi].team;
              DataStore._roleCache[rk] = { g: pData[pi].g, gs: pData[pi].gs };
            }
          }
          const cached = DataStore._roleCache[row.pitcher + '|' + row.team];
          if (cached) { g = cached.g; gs = cached.gs; }
        }
        g = g || 0; gs = gs || 0;
        // bulk season role, not the stint's own (Utils.seasonIsStarter)
        const isStarter = Utils.seasonIsStarter({ mlbId: row.mlbId, team: row.team, g: g, gs: gs });
        if (filters.role === 'SP' && !isStarter) return false;
        if (filters.role === 'RP' && isStarter) return false;
      }

      if (hasPitchType && selectedPitchTypes.indexOf('all') === -1) {
        if (selectedPitchTypes.indexOf(row.pitchType) === -1) return false;
      }
      // Min count: use PA for hitters, pitch count for pitchers and hitterPitch
      if (tab === 'hitter') {
        if (filters.minCount === 'Q') {
          if (!Utils.isQualified(row, qualCtx, false)) return false;
        } else if ((row.pa || 0) < filters.minCount) return false;
      } else {
        if (row.count < filters.minCount) return false;
      }
      if (tab === 'hitter' && filters.minSwings && row.nSwings < filters.minSwings) return false;
      if (tab === 'pitcher' && filters.minTbf && (row.pa || 0) < filters.minTbf) return false;
      if (tab === 'pitcher' && filters.minIp) {
        if (filters.minIp === 'Q') {
          if (!Utils.isQualified(row, qualCtx, true)) return false;
        } else if ((row.ip || 0) < filters.minIp) return false;
      }
      if ((tab === 'pitcher' || tab === 'hitter') && filters.minBip && row.nBip != null && row.nBip < filters.minBip) return false;
      if (tab === 'pitcher' && filters.minPitcherSwings && row.nSwings != null && row.nSwings < filters.minPitcherSwings) return false;
      if (filters.search) {
        const name = (row.pitcher || row.hitter || '').toLowerCase();
        if (name.indexOf(filters.search.toLowerCase()) === -1) return false;
      }
      return true;
    });
  },
};
