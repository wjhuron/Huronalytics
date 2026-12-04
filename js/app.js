(function () {
  let currentTab = 'pitcherStats';
  let currentSection = 'pitchers';  // 'home', 'pitchers', 'hitters'
  let viewMode = 'player'; // 'player' | 'team'
  // A link asked for team view before the micro data existed. Team view needs
  // that data, so the view starts as 'player' and switches when it arrives.
  // Until 2026-11-29 the request was dropped and saveURLState removed view=team
  // from the URL (scripts/audits/SITE_LOAD_STATES.md, L1).
  let pendingTeamView = false;
  // True once the micro data has either loaded or failed for good.
  let microSettled = false;
  const HEAVY_FAIL_TEXT = 'The full data did not load, so splits, date ranges, team view and player pages are unavailable. Reload the page to try again.';
  const TABLES_FAIL_TEXT = 'Part of the data did not load, so only the Pitcher Stats table is available. Reload the page to try again.';
  let selectedPitchTypes = []; // empty = all; or array of selected types
  let allData = []; // current filtered + sorted data (full, before pagination)
  let columnRangeFilters = {}; // { colKey: { min: number|null, max: number|null } }

  const TAB_SECTION = {
    pitcherStats: 'pitchers', pitchMetrics: 'pitchers',
    pitcherBattedBall: 'pitchers', pitcherSwingDecisions: 'pitchers',
    hitterStats: 'hitters', hitterBattedBall: 'hitters',
    hitterSwingDecisions: 'hitters', hitterBatTracking: 'hitters',
    hitterPitch: 'hitters',
    // Hidden Free Agents tabs (?roc=1 only, per Wally 2026-10-08). They BEHAVE
    // as pitcher / hitter tabs (isPitcherTab / isHitterTab); only the nav
    // section differs, via FA_TABS. Columns: leaderboard.js COLUMNS.faPitchers
    // / faHitters.
    faPitchers: 'pitchers', faHitters: 'hitters',
    // AAA Free Agents (2026-11-29): rows come final from data/aaa_free_agents.json
    // (AAA_FA_TABS below); they sit in the Free Agents nav section too.
    faAAAPitchers: 'pitchers', faAAAHitters: 'hitters',
    // Rule 5 tabs (2026-11-30): the same final-row tabs, from data/rule5_eligible.json.
    faR5Pitchers: 'pitchers', faR5Hitters: 'hitters',
    // Rule 5 Misc tabs (2026-12-04): the listed players' rows below Triple-A, from data/rule5_misc.json.
    faR5MiscPitchers: 'pitchers', faR5MiscHitters: 'hitters'
  };
  const FA_TABS = { faPitchers: true, faHitters: true, faAAAPitchers: true, faAAAHitters: true,
                    faR5Pitchers: true, faR5Hitters: true, faR5MiscPitchers: true, faR5MiscHitters: true };
  // Tabs whose rows come final from a static file (no aggregation): tab -> which list of the file. The Rule 5 tabs
  // are AAA tabs in every respect but the file (STATIC_LIST_OF), so they share every AAA_FA_TABS rule.
  const AAA_FA_TABS = { faAAAPitchers: 'pitchers', faAAAHitters: 'hitters', faR5Pitchers: 'pitchers', faR5Hitters: 'hitters',
                        faR5MiscPitchers: 'pitchers', faR5MiscHitters: 'hitters' };
  const STATIC_LIST_OF = { faAAAPitchers: 'aaaFreeAgents', faAAAHitters: 'aaaFreeAgents', faR5Pitchers: 'rule5', faR5Hitters: 'rule5',
                           faR5MiscPitchers: 'rule5Misc', faR5MiscHitters: 'rule5Misc' };
  // The Rule 5 Misc tabs open with no minimum (per Wally 2026-12-04): a row there can be a handful of tracked games.
  const NO_MIN_TABS = { faR5MiscPitchers: true, faR5MiscHitters: true };
  // Default minimums of the AAA tabs. A CONVENTION, not an optimum: no sample size separates signal from noise here
  // (on the 2026 Triple-A pool a hitter's xwOBA is half signal at about 200 PA and a pitcher's K-BB% at about 200
  // batters, which would hide half of the list). 5 IP removes 27 of 232 pitchers, 20 of them rehab or short stints of
  // players who are on the MLB tab; 50 PA removes 26 of 189 hitters, 16 of them on the MLB tab.
  const AAA_FA_MIN = { ip: 5, pa: 50 };

  const TAB_DATA = {
    pitcherStats: 'pitcher', pitchMetrics: 'pitch',
    pitcherBattedBall: 'pitcher', pitcherSwingDecisions: 'pitcher',
    hitterStats: 'hitter', hitterBattedBall: 'hitter',
    hitterSwingDecisions: 'hitter', hitterBatTracking: 'hitter',
    hitterPitch: 'hitterPitch',
    faPitchers: 'pitcher', faHitters: 'hitter',
    faAAAPitchers: 'pitcher', faAAAHitters: 'hitter',
    faR5Pitchers: 'pitcher', faR5Hitters: 'hitter',
    faR5MiscPitchers: 'pitcher', faR5MiscHitters: 'hitter'
  };

  const TAB_ROUTE = {
    pitcherStats: 'pitchers/stats', pitchMetrics: 'pitchers/pitch-metrics',
    pitcherBattedBall: 'pitchers/batted-ball', pitcherSwingDecisions: 'pitchers/plate-discipline',
    hitterStats: 'hitters/stats', hitterBattedBall: 'hitters/batted-ball',
    hitterSwingDecisions: 'hitters/plate-discipline', hitterBatTracking: 'hitters/bat-tracking',
    hitterPitch: 'hitters/pitch-type',
    faPitchers: 'free-agents/pitchers', faHitters: 'free-agents/hitters',
    faAAAPitchers: 'free-agents/aaa-pitchers', faAAAHitters: 'free-agents/aaa-hitters',
    faR5Pitchers: 'free-agents/rule5-pitchers', faR5Hitters: 'free-agents/rule5-hitters',
    faR5MiscPitchers: 'free-agents/rule5-misc-pitchers', faR5MiscHitters: 'free-agents/rule5-misc-hitters'
  };

  const ROUTE_TAB = {};
  Object.keys(TAB_ROUTE).forEach(function (t) { ROUTE_TAB[TAB_ROUTE[t]] = t; });

  const OLD_TAB_MAP = {
    pitcher: 'pitcherStats', pitch: 'pitchMetrics',
    hitterStats: 'hitterStats', hitterBattedBall: 'hitterBattedBall',
    hitterSwingDecisions: 'hitterSwingDecisions', hitterPitch: 'hitterPitch'
  };

  const PITCH_TYPE_TABS = {
    pitchMetrics: true, hitterPitch: true,
    pitcherBattedBall: true, pitcherSwingDecisions: true,
    hitterBattedBall: true, hitterSwingDecisions: true,
    hitterBatTracking: true
  };

  // Per-tab default sort. Falls back to alphabetical by player name.
  const TAB_DEFAULT_SORT = {
    pitcherStats:          { key: 'hpERA',      dir: 'asc' },
    // 2026-08-27 (per Wally): pitch tab leads with the stabilized grade, not
    // the noisy per-pitch xRV/100; swing tabs lead with CSW% (whole decision
    // space) and SD+ (the tab's namesake grade).
    pitchMetrics:          { key: 'stuffScore', dir: 'desc' },
    pitcherSwingDecisions: { key: 'cswPct',     dir: 'desc' },
    pitcherBattedBall:     { key: 'xwOBAcon',   dir: 'asc'  },
    hitterStats:           { key: 'processPlus', dir: 'desc' },
    hitterSwingDecisions:  { key: 'sdPlus',     dir: 'desc' },
    hitterBattedBall:      { key: 'bbPlus',     dir: 'desc' },
    hitterBatTracking:     { key: 'batSpeed',   dir: 'desc' },
    hitterPitch:           { key: 'xRv100',     dir: 'desc' },
    faPitchers:            { key: 'hpWARtot',   dir: 'desc' },
    faHitters:             { key: 'hpWARtot',   dir: 'desc' },
    // The Statcast grades lead: that is why these tabs are Triple-A only.
    faAAAPitchers:         { key: 'stuffScore', dir: 'desc' },
    faAAAHitters:          { key: 'xwOBA',      dir: 'desc' },
    faR5Pitchers:          { key: 'stuffScore', dir: 'desc' },
    faR5Hitters:           { key: 'xwOBA',      dir: 'desc' },
    faR5MiscPitchers:      { key: 'stuffScore', dir: 'desc' },
    faR5MiscHitters:       { key: 'xwOBA',      dir: 'desc' }
  };

  function defaultSortFor(tab) {
    const def = TAB_DEFAULT_SORT[tab];
    if (def) return { key: def.key, dir: def.dir };
    return { key: isHitterTab(tab) ? 'hitter' : 'pitcher', dir: 'asc' };
  }

  function isHitterTab(tab) {
    return TAB_SECTION[tab] === 'hitters';
  }

  function isPitcherTab(tab) {
    return TAB_SECTION[tab] === 'pitchers';
  }

  let teamSelect, throwsSelect, vsHandSelect, minCountInput, minSwingsInput, searchInput;
  let minIpInput, minTbfInput, minBipInput, minPitcherSwingsInput;
  let dateStartInput, dateEndInput;
  let sidePanel, panelOverlay, panelClose;

  // ?roc=1 URL parameter enables hidden ROC team filter
  const rocMode = (new URLSearchParams(window.location.search)).get('roc') === '1';
  window._rocMode = rocMode;

  // CatchProbCalc rides the same secret link (2026-08-17). The nav entry ships
  // display:none in index.html so it never flashes, and only ?roc=1 reveals it.
  // TradeBoard has no nav entry at all and is not revealed by any flag.
  if (rocMode) {
    const catchTab = document.getElementById('catch-tab');
    if (catchTab) catchTab.style.display = 'inline-block';
    // The Free Agents section rides the same link (per Wally 2026-10-08).
    const faTab = document.getElementById('fa-section-tab');
    if (faTab) faTab.style.display = '';
    // Team by Month rides the same link (per Wally 2026-10-24).
    const tmTab = document.getElementById('tm-section-tab');
    if (tmTab) tmTab.style.display = '';
  }

  // One line above the table for the state of the background data: a filter
  // that waits for it, or a load that failed. Built on demand, so index.html
  // and the css need no change; pass a falsy value to hide it.
  function setDataBanner(text) {
    var el = document.getElementById('data-banner');
    if (!text) { if (el) el.style.display = 'none'; return; }
    if (!el) {
      var tw = document.querySelector('.table-wrapper');
      if (!tw || !tw.parentNode) return;
      el = document.createElement('div');
      el.id = 'data-banner';
      el.className = 'no-results';
      el.setAttribute('role', 'status');
      tw.parentNode.insertBefore(el, tw);
    }
    el.textContent = text;
    el.style.display = '';
  }

  function playerNotFound() {
    history.replaceState(null, '', '#home');
    showHome();
  }

  // Called once the heavy chunk + Aggregator are ready: undo the degraded
  // no-micro state that setupFilters applied during the core-only window.
  function enableMicroFilters() {
    var dateStartInput = document.getElementById('date-start');
    var dateEndInput = document.getElementById('date-end');
    var vsHandSelect = document.getElementById('vs-hand-filter');   // was 'vs-hand-select' (no such element) from 73049b39e until 2026-10-08: vs Hand never re-enabled
    if (Aggregator.loaded && Aggregator.data && Aggregator.data.lookups.dates.length > 0) {
      var dates = Aggregator.data.lookups.dates;
      if (dateStartInput) {
        dateStartInput.min = dates[0]; dateStartInput.max = dates[dates.length - 1];
        dateStartInput.disabled = false; dateStartInput.title = '';
      }
      if (dateEndInput) {
        dateEndInput.min = dates[0]; dateEndInput.max = dates[dates.length - 1];
        dateEndInput.disabled = false; dateEndInput.title = '';
      }
    }
    // The heavy chunk can arrive with no micro data in it (Aggregator.load then
    // settles with loaded === false). Until 2026-11-29 vs Hand and the view
    // toggle were enabled anyway: vs Hand showed season rows and Team showed an
    // empty table (SITE_LOAD_STATES.md, L7). Leave them off; refresh() shows why.
    if (!Aggregator.loaded) return;
    if (vsHandSelect) { vsHandSelect.disabled = false; vsHandSelect.title = ''; }
    var vmGroup = document.getElementById('view-mode-group');
    if (vmGroup) vmGroup.style.display = FA_TABS[currentTab] ? 'none' : '';
  }

  function init() {
    // Two-stage data load (embed split 2026-07-29): render the leaderboards
    // from the core chunk immediately; the heavy chunk (micro + details)
    // prefetches in the background and enables filters/player pages via
    // enableMicroFilters() when it lands.
    DataStore.whenHeavy(function () {
      Aggregator.load(DataStore.active().microData).then(function () {
        microSettled = true;
        enableMicroFilters();
        if (pendingTeamView) {
          // Only if the visitor is still on the link that asked for it.
          var stillAsked = /[?&]view=team(&|$)/.test(window.location.hash);
          pendingTeamView = false;
          if (stillAsked && Aggregator.loaded && !FA_TABS[currentTab] && !PlayerPage.isOpen) {
            viewMode = 'team';
            applyViewModeUI();
          }
        }
        refresh();
        // Hand splits ride behind the background data (small; never on the
        // first-paint path), so vs Hand and the player-page platoon panels
        // have them ready. A failure is logged; refresh() retries on vs Hand.
        DataStore.loadHandSplits().catch(function (e) {
          console.error('Hand splits prefetch failed:', e);
        });
      }).catch(function (e) { microSettled = true; console.error('Aggregator init failed:', e); });
    });
    DataStore.whenTablesFail(function () {
      // The tab on screen may be one that can never render now.
      if (DataStore.metadata) refresh();
    });
    DataStore.whenHeavyFails(function () {
      microSettled = true;
      pendingTeamView = false;
      document.body.style.cursor = '';
      setDataBanner(HEAVY_FAIL_TEXT);
      // A direct player link can never open now. Show the pitcher board, which
      // needs the core chunk only, under the banner.
      if (window.location.hash.indexOf('#player=') === 0 && !PlayerPage.isOpen) {
        history.replaceState(null, '', '#pitchers/stats');
        handleRoute();
      }
    });
    DataStore.load().then(function () {
      if (!DataStore.metadata) {
        document.getElementById('no-results').textContent = 'Failed to load data.';
        document.getElementById('no-results').style.display = '';
        return;
      }
      setupDOM();
      setupFilters();
      setupTabs();
      setupToolbar();
      setupPagination();
      setupSidePanel();
      setupCompareModal();
      setupPercentileTooltips();
      setupPctlTapTooltips();
      setupScrollHints();
      setupKeyboardNav();
      setupColumnSettings();
      setupRangeFilters();

      // Homepage counts = distinct players with at least one MLB appearance.
      // ROC/AAA-only players are excluded; a player with both MLB and AAA
      // stints counts once, and a traded player's per-team + 2TM/3TM aggregate
      // rows collapse to a single mlbId (no double counting). Precomputed in
      // process_data now — counting them here would have meant keeping the
      // 13.9 MB hitterData in data_core to render two numbers.
      const pitcherCount = document.getElementById('home-pitcher-count');
      const hitterCount = document.getElementById('home-hitter-count');
      const homeCounts = DataStore.metadata.homeCounts || {};
      if (pitcherCount && homeCounts.pitchers != null) {
        pitcherCount.textContent = homeCounts.pitchers + ' pitchers';
      }
      if (hitterCount && homeCounts.hitters != null) {
        hitterCount.textContent = homeCounts.hitters + ' hitters';
      }

      document.getElementById('player-back').addEventListener('click', function () {
        PlayerPage.close();
      });

      window.addEventListener('hashchange', function () {
        handleRoute();
      });

      handleRoute();

      // A direct #player= link has nothing to paint until the heavy chunk is
      // in: handleRoute returns without a leaderboard or the home page. Keep the
      // overlay up for that wait instead of showing bare controls over an empty
      // table (L4). Every other route paints from the core chunk at once.
      var overlay = document.getElementById('loading-overlay');
      var waitsForPlayer = window.location.hash.indexOf('#player=') === 0 &&
                           !DataStore.heavyReady && !DataStore.heavyFailed;
      if (overlay && waitsForPlayer) {
        DataStore.whenHeavy(function () { overlay.remove(); });
        DataStore.whenHeavyFails(function () { overlay.remove(); });
      } else if (overlay) {
        overlay.remove();
      }
    }).catch(function (err) {
      console.error('Failed to load data:', err);
      document.getElementById('no-results').textContent = 'Error loading data. Please refresh.';
      document.getElementById('no-results').style.display = '';
      var overlay = document.getElementById('loading-overlay');
      if (overlay) overlay.remove();
    });
  }

  function handleRoute() {
    const hash = window.location.hash.replace(/^#/, '');

    if (hash.indexOf('player=') === 0) {
      const m = hash.match(/^player=(\d+)(?:&pteam=([A-Za-z0-9]+))?/);
      if (m && !PlayerPage.isOpen) {
        var preferTeam = m[2] || (teamSelect ? teamSelect.value : null);
        if (preferTeam === 'all') preferTeam = null;
        var pid = m[1];
        if (DataStore.heavyReady) {
          if (PlayerPage.open(pid, preferTeam) === false) playerNotFound();
        } else if (DataStore.heavyFailed) {
          history.replaceState(null, '', '#pitchers/stats');
          handleRoute();
        } else {
          // Wait here, not in PlayerPage's click queue, so an unknown id can
          // go home and a visitor who left the link is not pulled back to it.
          document.body.style.cursor = 'progress';
          DataStore.whenHeavy(function () {
            document.body.style.cursor = '';
            if (PlayerPage.isOpen) return;
            if (window.location.hash.replace(/^#/, '').indexOf('player=' + pid) !== 0) return;
            if (PlayerPage.open(pid, preferTeam) === false) playerNotFound();
          });
        }
      }
      return;
    }

    if (PlayerPage.isOpen) {
      PlayerPage.close();
    }

    if (!hash || hash === 'home') {
      showHome();
      return;
    }

    // Backward compat: old format like "tab=pitcher&team=NYY"
    if (hash.indexOf('tab=') !== -1) {
      const oldParams = Utils.readHash();
      const newTab = OLD_TAB_MAP[oldParams.tab] || oldParams.tab || 'pitcherStats';
      if (oldParams.team) teamSelect.value = oldParams.team;
      if (oldParams.throws) throwsSelect.value = oldParams.throws;
      if (oldParams.vsHand) vsHandSelect.value = oldParams.vsHand;
      if (oldParams.min) minCountInput.value = oldParams.min;
      if (oldParams.search) searchInput.value = oldParams.search;
      if (oldParams.sort) Leaderboard.currentSort.key = oldParams.sort;
      if (oldParams.dir) Leaderboard.currentSort.dir = oldParams.dir;
      if (oldParams.page) Leaderboard.currentPage = parseInt(oldParams.page, 10) || 1;
      navigateToTab(newTab);
      return;
    }

    const parts = hash.split('?');
    let routePart = parts[0];
    if (routePart === 'pitchers/swing-decisions') routePart = 'pitchers/plate-discipline';
    if (routePart === 'hitters/swing-decisions') routePart = 'hitters/plate-discipline';
    if (routePart === 'abs' || routePart.indexOf('abs/') === 0) {
      const av = routePart.split('/')[1] || 'leaders';
      showAbs(['leaders', 'matrix', 'film', 'zone'].indexOf(av) >= 0 ? av : 'leaders', true, parts[1]);
      return;
    }
    if (rocMode && (routePart === 'team-months' || routePart.indexOf('team-months/') === 0)) {
      showTeamMonths(routePart.split('/')[1] || 'stats', true, parts[1]);
      return;
    }
    let tab = ROUTE_TAB[routePart];
    if (tab && FA_TABS[tab] && !rocMode) tab = null;    // hidden without ?roc=1
    if (tab) {
      if (parts[1]) {
        const qp = {};
        parts[1].split('&').forEach(function (p) {
          const kv = p.split('=');
          qp[kv[0]] = decodeURIComponent(kv[1] || '');
        });
        function _setIfValid(sel, val) {
          for (var oi = 0; oi < sel.options.length; oi++) {
            if (sel.options[oi].value === val) { sel.value = val; return; }
          }
        }
        viewMode = (qp.view === 'team' && Aggregator.loaded) ? 'team' : 'player';
        pendingTeamView = (qp.view === 'team' && !Aggregator.loaded && !microSettled);
        if (qp.team) _setIfValid(teamSelect, qp.team);
        if (qp.throws) _setIfValid(throwsSelect, qp.throws);
        if (qp.vsHand) _setIfValid(vsHandSelect, qp.vsHand);
        if (qp.min) _setIfValid(minCountInput, qp.min);
        if (qp.search) searchInput.value = qp.search.substring(0, 50);
        if (qp.dateStart && /^\d{4}-\d{2}-\d{2}$/.test(qp.dateStart)) dateStartInput.value = qp.dateStart;
        if (qp.dateEnd && /^\d{4}-\d{2}-\d{2}$/.test(qp.dateEnd)) dateEndInput.value = qp.dateEnd;
        var urlState = {};
        if (qp.sort) urlState.sortKey = qp.sort;
        if (qp.dir) urlState.sortDir = qp.dir;
        if (qp.page) urlState.page = parseInt(qp.page, 10) || 1;
        if (qp.pitch) urlState.pitchTypes = qp.pitch.split(',');
        if (qp.role) document.getElementById('role-filter').value = qp.role;
        if (qp.fa === '1') {
          document.getElementById('status-filter').value = 'fa';
          minIpInput.value = '0';
          if (!qp.min) minCountInput.value = '1';
        }
      }
      navigateToTab(tab, true, urlState);  // true = don't push hash (already there)
    } else {
      showHome();
    }
  }

  function showHome() {
    currentSection = 'home';
    document.getElementById('home-page').style.display = '';
    document.querySelector('.controls').style.display = 'none';
    document.querySelector('.toolbar').style.display = 'none';
    document.querySelector('.table-wrapper').style.display = 'none';
    document.getElementById('pagination').style.display = 'none';
    const banner = document.getElementById('tab-banner');
    if (banner) banner.style.display = 'none';
    const pctlLeg = document.getElementById('pctl-legend');
    if (pctlLeg) pctlLeg.style.display = 'none';

    document.querySelectorAll('.section-tab').forEach(function (t) { t.classList.remove('active'); });
    const homeBtn = document.querySelector('.section-tab[data-section="home"]');
    if (homeBtn) homeBtn.classList.add('active');

    document.getElementById('pitcher-subtabs').style.display = 'none';
    document.getElementById('hitter-subtabs').style.display = 'none';
    document.getElementById('fa-subtabs').style.display = 'none';
    hideAbs();
    hideTeamMonths();
  }

  function hideAbs() {
    const ap = document.getElementById('abs-page');
    if (ap) ap.style.display = 'none';
    const as = document.getElementById('abs-subtabs');
    if (as) as.style.display = 'none';
  }

  function hideTeamMonths() {
    const tp = document.getElementById('tm-page');
    if (tp) tp.style.display = 'none';
    const ts = document.getElementById('tm-subtabs');
    if (ts) ts.style.display = 'none';
  }

  // Hidden Team by Month section (?roc=1 only): self-contained like ABS,
  // rendered by js/team-months.js from data/team_months/.
  function showTeamMonths(view, skipHash, query) {
    currentSection = 'teammonths';
    if (window.TeamMonths) TeamMonths.setView(view || 'stats', query);
    view = (window.TeamMonths && TeamMonths.VIEWS[view]) ? view : 'stats';
    if (!skipHash) window.location.hash = 'team-months/' + view + '?team=' + encodeURIComponent(window.TeamMonths ? TeamMonths.currentTeam() : 'MIN');
    document.getElementById('home-page').style.display = 'none';
    document.querySelector('.controls').style.display = 'none';
    document.querySelector('.toolbar').style.display = 'none';
    document.querySelector('.table-wrapper').style.display = 'none';
    document.getElementById('pagination').style.display = 'none';
    const banner = document.getElementById('tab-banner'); if (banner) banner.style.display = 'none';
    const pctlLeg = document.getElementById('pctl-legend'); if (pctlLeg) pctlLeg.style.display = 'none';
    document.getElementById('pitcher-subtabs').style.display = 'none';
    document.getElementById('hitter-subtabs').style.display = 'none';
    document.getElementById('fa-subtabs').style.display = 'none';
    hideAbs();
    document.getElementById('tm-page').style.display = '';
    document.getElementById('tm-subtabs').style.display = '';
    document.querySelectorAll('.section-tab').forEach(function (t) { t.classList.remove('active'); t.setAttribute('aria-selected', 'false'); });
    const sb = document.querySelector('.section-tab[data-section="teammonths"]');
    if (sb) { sb.classList.add('active'); sb.setAttribute('aria-selected', 'true'); }
    document.querySelectorAll('#tm-subtabs .tab').forEach(function (t) {
      const on = t.getAttribute('data-tmview') === view;
      t.classList.toggle('active', on); t.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    if (window.TeamMonths) TeamMonths.render();
  }

  function showAbs(view, skipHash, absQuery) {
    currentSection = 'abs';
    if (!skipHash) window.location.hash = 'abs/' + (view || 'leaders');
    // hide the pitch-data leaderboard UI and home
    document.getElementById('home-page').style.display = 'none';
    document.querySelector('.controls').style.display = 'none';
    document.querySelector('.toolbar').style.display = 'none';
    document.querySelector('.table-wrapper').style.display = 'none';
    document.getElementById('pagination').style.display = 'none';
    const banner = document.getElementById('tab-banner'); if (banner) banner.style.display = 'none';
    const pctlLeg = document.getElementById('pctl-legend'); if (pctlLeg) pctlLeg.style.display = 'none';
    document.getElementById('pitcher-subtabs').style.display = 'none';
    document.getElementById('hitter-subtabs').style.display = 'none';
    document.getElementById('fa-subtabs').style.display = 'none';
    hideTeamMonths();
    document.getElementById('abs-page').style.display = '';
    document.getElementById('abs-subtabs').style.display = '';
    document.querySelectorAll('.section-tab').forEach(function (t) { t.classList.remove('active'); t.setAttribute('aria-selected', 'false'); });
    const sb = document.querySelector('.section-tab[data-section="abs"]');
    if (sb) { sb.classList.add('active'); sb.setAttribute('aria-selected', 'true'); }
    document.querySelectorAll('.abs-tab').forEach(function (t) {
      const on = t.getAttribute('data-absview') === (view || 'leaders');
      t.classList.toggle('active', on); t.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    if (window.ABS) { ABS.setView(view || 'leaders', absQuery); ABS.render(); }
  }

  function showLeaderboard() {
    document.getElementById('home-page').style.display = 'none';
    hideAbs();
    hideTeamMonths();
    document.querySelector('.controls').style.display = '';
    document.querySelector('.toolbar').style.display = '';
    document.querySelector('.table-wrapper').style.display = '';
    document.getElementById('pagination').style.display = '';
    const pctlLeg = document.getElementById('pctl-legend');
    if (pctlLeg) pctlLeg.style.display = '';
  }

  var _navigating = false;
  function navigateToTab(tab, skipHash, urlState) {
    if (_navigating) return;
    _navigating = true;
    try {
    const prevTab = currentTab;
    currentTab = tab;
    currentSection = TAB_SECTION[tab];
    const navSection = FA_TABS[tab] ? 'freeagents' : currentSection;

    if (!skipHash) {
      pendingTeamView = false;      // the visitor chose a tab; the link's view no longer applies
      window.location.hash = TAB_ROUTE[tab];
    }

    showLeaderboard();

    // Update section tabs + ARIA
    document.querySelectorAll('.section-tab').forEach(function (t) {
      t.classList.remove('active');
      t.setAttribute('aria-selected', 'false');
    });
    const sectionBtn = document.querySelector('.section-tab[data-section="' + navSection + '"]');
    if (sectionBtn) { sectionBtn.classList.add('active'); sectionBtn.setAttribute('aria-selected', 'true'); }

    document.getElementById('pitcher-subtabs').style.display = navSection === 'pitchers' ? '' : 'none';
    document.getElementById('hitter-subtabs').style.display = navSection === 'hitters' ? '' : 'none';
    document.getElementById('fa-subtabs').style.display = navSection === 'freeagents' ? '' : 'none';

    document.querySelectorAll('.nav-subtabs .tab').forEach(function (t) {
      t.classList.remove('active');
      t.setAttribute('aria-selected', 'false');
    });
    const activeTab = document.querySelector('.tab[data-tab="' + tab + '"]');
    if (activeTab) { activeTab.classList.add('active'); activeTab.setAttribute('aria-selected', 'true'); }

    Leaderboard.initHiddenColumns(currentTab);
    Leaderboard.currentSort = defaultSortFor(currentTab);
    Leaderboard.currentPage = 1;
    Leaderboard.keyboardFocusIndex = -1;

    document.getElementById('pitch-type-filter-group').style.display =
      PITCH_TYPE_TABS[currentTab] ? '' : 'none';

    document.getElementById('min-swings-filter-group').style.display =
      (isHitterTab(currentTab) && currentTab !== 'hitterPitch' && currentTab !== 'hitterBattedBall') ? '' : 'none';

    // The Free Agents pitcher page carries Min IP AND Min Pitches (per Wally
    // 2026-10-09); Pitchers > Stats keeps Min IP / Min TBF.
    document.getElementById('min-ip-filter-group').style.display =
      (currentTab === 'pitcherStats' || currentTab === 'faPitchers' || AAA_FA_TABS[currentTab] === 'pitchers') ? '' : 'none';
    document.getElementById('min-tbf-filter-group').style.display =
      currentTab === 'pitcherStats' ? '' : 'none';
    document.getElementById('min-bip-filter-group').style.display =
      (currentTab === 'pitcherBattedBall' || currentTab === 'hitterBattedBall') ? '' : 'none';
    document.getElementById('min-pitcher-swings-filter-group').style.display =
      currentTab === 'pitcherSwingDecisions' ? '' : 'none';

    const isPitcherTab = currentTab === 'pitcherStats' || currentTab === 'pitchMetrics' ||
                       currentTab === 'pitcherBattedBall' || currentTab === 'pitcherSwingDecisions' ||
                       currentTab === 'faPitchers' || AAA_FA_TABS[currentTab] === 'pitchers';
    document.getElementById('role-filter-group').style.display = isPitcherTab ? '' : 'none';

    // Hide Min Pitches on pitcherStats (uses Min IP / Min TBF instead)
    document.getElementById('min-count').parentElement.style.display =
      currentTab === 'pitcherStats' ? 'none' : '';

    selectedPitchTypes = [];
    if (currentTab === 'hitterPitch') {
      buildHitterPitchChips(false);
    } else if (PITCH_TYPE_TABS[currentTab] && isHitterTab(currentTab)) {
      buildHitterPitchChips(false);
    } else if (PITCH_TYPE_TABS[currentTab]) {
      buildPitchChipsWithAll();
    } else {
      buildPitchChips();
    }

    const throwsLabel = document.querySelector('#throws-filter-group label');
    if (throwsLabel) {
      throwsLabel.textContent = isHitterTab(currentTab) ? 'Bats' : 'Throws';
    }
    const minCountLabel = document.querySelector('[for="min-count"]');
    // hitterPitch joined the Min PA tabs 2026-08-06 (per Wally): its outcome
    // stats are PA-denominated, so the minimum is now PA there too.
    const isMinPA = isHitterTab(currentTab);
    if (minCountLabel) {
      minCountLabel.textContent = isMinPA ? 'Min PA' : 'Min Pitches';
    }
    const savedVal = minCountInput.value;
    const paOpts = [['Q','Qualified'],['1','1'],['10','10'],['25','25'],['50','50'],['75','75'],['100','100'],['150','150']];
    const pitchOpts = [['Q','Qualified'],['1','1'],['10','10'],['25','25'],['50','50'],['100','100'],['150','150'],['200','200']];
    const opts = isMinPA ? paOpts : pitchOpts;
    minCountInput.innerHTML = '';
    for (let oi = 0; oi < opts.length; oi++) {
      const o = document.createElement('option');
      o.value = opts[oi][0]; o.textContent = opts[oi][1];
      minCountInput.appendChild(o);
    }
    let found = false;
    for (let oi2 = 0; oi2 < minCountInput.options.length; oi2++) {
      if (minCountInput.options[oi2].value === savedVal) { found = true; break; }
    }
    minCountInput.value = found ? savedVal : 'Q';
    updateVsHandLabels();
    searchInput.placeholder = isHitterTab(currentTab) ? 'Hitter name...' : 'Pitcher name...';

    document.getElementById('compare-btn').style.display = isHitterTab(currentTab) ? 'none' : '';

    const banner = document.getElementById('tab-banner');
    if (banner) {
      banner.style.display = 'none';
    }

    columnRangeFilters = {};
    updateRangeFilterBadge();

    if (urlState) {
      if (urlState.sortKey) Leaderboard.currentSort.key = urlState.sortKey;
      if (urlState.sortDir) Leaderboard.currentSort.dir = urlState.sortDir;
      if (urlState.page) Leaderboard.currentPage = urlState.page;
      if (urlState.pitchTypes && urlState.pitchTypes.length) {
        selectedPitchTypes = urlState.pitchTypes;
        updateHitterPitchChipVisuals();
      }
    }

    // Free Agents tabs: always the FA pool, the whole of it, colored (the same
    // settings the Status filter applies). Leaving them restores the defaults.
    const statusSel = document.getElementById('status-filter');
    if (FA_TABS[tab]) {
      viewMode = 'player';
      statusSel.value = 'fa';
      minIpInput.value = '0';
      minCountInput.value = '1';
      // AAA Free Agents open at 5 IP / 50 PA (per Wally 2026-11-29), a screen for rehab stints and cups of coffee, not a
      // reliability gate: AAA_FA_MIN below says what was measured. Both stay adjustable.
      if (AAA_FA_TABS[tab] === 'pitchers' && !NO_MIN_TABS[tab]) minIpInput.value = String(AAA_FA_MIN.ip);
      if (AAA_FA_TABS[tab] === 'hitters' && !NO_MIN_TABS[tab]) minCountInput.value = String(AAA_FA_MIN.pa);
    } else if (FA_TABS[prevTab]) {
      statusSel.value = 'all';
      minIpInput.value = 'Q';
      minCountInput.value = 'Q';
    }

    applyViewModeUI();
    // AAA Free Agents rows are final (no split data, no min swings count beyond the row's own).
    const vsHandGroup = vsHandSelect.closest('.filter-group');
    if (vsHandGroup) vsHandGroup.style.display = AAA_FA_TABS[currentTab] ? 'none' : '';
    if (AAA_FA_TABS[currentTab]) vsHandSelect.value = 'all';
    // The Triple-A hitter rows carry no batting side, so the Bats filter has nothing to read there.
    const throwsGroup = throwsSelect.closest('.filter-group');
    if (throwsGroup) throwsGroup.style.display = AAA_FA_TABS[currentTab] === 'hitters' ? 'none' : '';
    if (AAA_FA_TABS[currentTab] === 'hitters') throwsSelect.value = 'all';

    refresh();
    scrollTableToTop();
    } finally {
      _navigating = false;
    }
  }

  // Sync toggle buttons + filter-control visibility with the player/team view.
  // Re-applies the tab-specific rules for the controls that team view hides,
  // so flipping back to player view restores them without a tab change.
  function applyViewModeUI() {
    const team = viewMode === 'team';
    document.querySelectorAll('#view-mode-toggle .view-mode-btn').forEach(function (b) {
      const active = b.getAttribute('data-mode') === viewMode;
      b.classList.toggle('active', active);
      b.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    document.getElementById('compare-btn').style.display =
      (team || isHitterTab(currentTab)) ? 'none' : '';
    document.getElementById('min-count').parentElement.style.display =
      (team || currentTab === 'pitcherStats') ? 'none' : '';
    document.getElementById('min-swings-filter-group').style.display =
      (!team && isHitterTab(currentTab) && currentTab !== 'hitterPitch' && currentTab !== 'hitterBattedBall') ? '' : 'none';
    document.getElementById('min-ip-filter-group').style.display =
      (!team && (currentTab === 'pitcherStats' || currentTab === 'faPitchers' || AAA_FA_TABS[currentTab] === 'pitchers')) ? '' : 'none';
    document.getElementById('min-tbf-filter-group').style.display =
      (!team && currentTab === 'pitcherStats') ? '' : 'none';
    document.getElementById('min-bip-filter-group').style.display =
      (!team && (currentTab === 'pitcherBattedBall' || currentTab === 'hitterBattedBall')) ? '' : 'none';
    document.getElementById('min-pitcher-swings-filter-group').style.display =
      (!team && currentTab === 'pitcherSwingDecisions') ? '' : 'none';
    document.getElementById('status-filter-group').style.display = (team || FA_TABS[currentTab]) ? 'none' : '';
    const vmGroupFa = document.getElementById('view-mode-group');
    if (FA_TABS[currentTab]) vmGroupFa.style.display = 'none';
    else if (Aggregator.loaded) vmGroupFa.style.display = '';
    searchInput.placeholder = team ? 'Team...' :
      (isHitterTab(currentTab) ? 'Hitter name...' : 'Pitcher name...');
  }

  function setupDOM() {
    teamSelect = document.getElementById('team-filter');
    throwsSelect = document.getElementById('throws-filter');
    vsHandSelect = document.getElementById('vs-hand-filter');
    minCountInput = document.getElementById('min-count');
    minSwingsInput = document.getElementById('min-swings');
    minIpInput = document.getElementById('min-ip');
    minTbfInput = document.getElementById('min-tbf');
    minBipInput = document.getElementById('min-bip');
    minPitcherSwingsInput = document.getElementById('min-pitcher-swings');
    searchInput = document.getElementById('search-input');
    dateStartInput = document.getElementById('date-start');
    dateEndInput = document.getElementById('date-end');
    sidePanel = document.getElementById('side-panel');
    panelOverlay = document.getElementById('panel-overlay');
    panelClose = document.getElementById('panel-close');

    const tableContainer = document.getElementById('table-container');
    if (tableContainer) {
      tableContainer.addEventListener('scroll', function () {
        if (tableContainer.scrollLeft > 0) {
          tableContainer.classList.add('scrolled-h');
        } else {
          tableContainer.classList.remove('scrolled-h');
        }
      });
    }
  }

  function rebuildTeamDropdown() {
    teamSelect.innerHTML = '<option value="all">All Teams</option>';
    const rocTeams = (DataStore.metadata.rocTeams || []);
    DataStore.metadata.teams.forEach(function(team) {
      if (team === 'WBC') return;
      // Hide ROC/AAA teams unless ?roc=1 URL parameter is present
      if (rocTeams.indexOf(team) !== -1 && !window._rocMode) return;
      const opt = document.createElement('option');
      opt.value = team;
      opt.textContent = team;
      teamSelect.appendChild(opt);
    });
  }

  function setupFilters() {
    rebuildTeamDropdown();

    buildPitchChips();

    const genDate = document.getElementById('generated-date');
    if (genDate) genDate.textContent = DataStore.metadata.generatedAt;
    const freshness = document.getElementById('data-freshness');
    if (freshness && DataStore.metadata.generatedAt) {
      freshness.textContent = '| Updated ' + DataStore.metadata.generatedAt;
    }

    // Set date range min/max from micro data dates
    if (Aggregator.loaded && Aggregator.data && Aggregator.data.lookups.dates.length > 0) {
      const dates = Aggregator.data.lookups.dates;
      dateStartInput.min = dates[0];
      dateStartInput.max = dates[dates.length - 1];
      dateEndInput.min = dates[0];
      dateEndInput.max = dates[dates.length - 1];
    }

    // Disable vs-hand and date filters if micro data not available
    if (!Aggregator.loaded) {
      vsHandSelect.disabled = true;
      vsHandSelect.title = 'Loading full data\u2026';
      dateStartInput.disabled = true;
      dateEndInput.disabled = true;
      dateStartInput.title = 'Loading full data\u2026';
      dateEndInput.title = 'Loading full data\u2026';
      // Team aggregation also needs micro data
      const vmGroup = document.getElementById('view-mode-group');
      if (vmGroup) vmGroup.style.display = 'none';
      viewMode = 'player';
    }

    document.querySelectorAll('#view-mode-toggle .view-mode-btn').forEach(function (btn) {
      btn.addEventListener('click', function () {
        const mode = btn.getAttribute('data-mode');
        if (mode === viewMode) return;
        viewMode = mode;
        Leaderboard.currentPage = 1;
        Leaderboard.keyboardFocusIndex = -1;
        applyViewModeUI();
        refresh();
      });
    });

    teamSelect.addEventListener('change', function () { Leaderboard.currentPage = 1; refresh(); });
    throwsSelect.addEventListener('change', function () { Leaderboard.currentPage = 1; refresh(); });
    vsHandSelect.addEventListener('change', function () { Leaderboard.currentPage = 1; refresh(); });
    minCountInput.addEventListener('change', function () { Leaderboard.currentPage = 1; refresh(); });
    minSwingsInput.addEventListener('input', function () { Leaderboard.currentPage = 1; refresh(); });
    minIpInput.addEventListener('change', function () { Leaderboard.currentPage = 1; refresh(); });
    minTbfInput.addEventListener('input', function () { Leaderboard.currentPage = 1; refresh(); });
    minBipInput.addEventListener('input', function () { Leaderboard.currentPage = 1; refresh(); });
    minPitcherSwingsInput.addEventListener('input', function () { Leaderboard.currentPage = 1; refresh(); });
    document.getElementById('role-filter').addEventListener('change', function () { Leaderboard.currentPage = 1; refresh(); });
    document.getElementById('status-filter').addEventListener('change', function () {
      // Free Agents opens on the whole pool: Min IP 0 and Min PA / Pitches 1.
      // Leaving it restores the Qualified defaults.
      const fa = this.value === 'fa';
      minIpInput.value = fa ? '0' : 'Q';
      minCountInput.value = fa ? '1' : 'Q';
      Leaderboard.currentPage = 1;
      refresh();
    });
    dateStartInput.addEventListener('change', function () { Leaderboard.currentPage = 1; refresh(); });
    dateEndInput.addEventListener('change', function () { Leaderboard.currentPage = 1; refresh(); });

    let searchTimer = null;
    searchInput.addEventListener('input', function () {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(function () { Leaderboard.currentPage = 1; refresh(); }, 200);
    });
  }

  // Standard pitch type ordering used across all tabs
  const PITCH_TYPE_ORDER = [
    'FF', 'SI', '|',
    'FC', 'SL', 'ST', 'CU', 'SV', '|',
    'CH', 'FS', 'KN'
  ];

  // Ordered chip list for hitterPitch tab (adds All + categories before the standard order)
  const HITTER_PITCH_CHIP_ORDER = [
    'All', '|',
    'Hard', 'Breaking', 'Offspeed', '|'
  ].concat(PITCH_TYPE_ORDER);

  // Category chip colors
  // Shared chip creation helper — avoids duplicating DOM logic across 3 builders
  function _createChip(item, onClick, isSelected) {
    const color = (item === 'All' ? '#888' : Utils.CATEGORY_COLORS[item]) || Utils.getPitchColor(item);
    const btn = document.createElement('button');
    btn.className = 'pitch-chip';
    btn.textContent = item;
    btn.setAttribute('data-pitch', item);
    btn.style.setProperty('--chip-bg', color);
    btn.style.borderColor = color;
    if (item === 'SI' || item === 'SV') btn.style.color = '';
    if (Utils.PITCH_TYPE_LABELS[item]) btn.title = Utils.pitchTypeLabel(item);

    if (isSelected) {
      btn.classList.add('selected');
      btn.style.backgroundColor = color;
      btn.style.borderColor = 'transparent';
    }

    btn.addEventListener('click', function () {
      onClick(item, btn);
      Leaderboard.currentPage = 1;
      refresh();
    });
    return btn;
  }

  function _appendDivider(container) {
    const divider = document.createElement('span');
    divider.className = 'chip-divider';
    container.appendChild(divider);
  }

  function buildPitchChips() {
    const container = document.getElementById('pitch-type-chips');
    container.innerHTML = '';
    const available = DataStore.metadata.pitchTypes;

    PITCH_TYPE_ORDER.forEach(function (item) {
      if (item === '|') { _appendDivider(container); return; }
      if (available.indexOf(item) === -1) return;
      container.appendChild(_createChip(item, togglePitchChip, false));
    });
  }

  function buildPitchChipsWithAll() {
    const container = document.getElementById('pitch-type-chips');
    container.innerHTML = '';
    const available = DataStore.metadata.pitchTypes;
    selectedPitchTypes = ['All'];

    container.appendChild(_createChip('All', function (item) { toggleHitterPitchChip(item); }, true));
    _appendDivider(container);

    // Category chips combine member pitch types into one row per pitcher/team
    ['Hard', 'Breaking', 'Offspeed'].forEach(function (item) {
      container.appendChild(_createChip(item, function (it) { toggleHitterPitchChip(it); }, false));
    });
    _appendDivider(container);

    PITCH_TYPE_ORDER.forEach(function (item) {
      if (item === '|') { _appendDivider(container); return; }
      if (available.indexOf(item) === -1) return;
      container.appendChild(_createChip(item, function (it) { toggleHitterPitchChip(it); }, false));
    });
  }

  function buildHitterPitchChips(preserveSelection) {
    const container = document.getElementById('pitch-type-chips');
    container.innerHTML = '';
    if (!preserveSelection) { selectedPitchTypes = ['All']; }

    HITTER_PITCH_CHIP_ORDER.forEach(function (item) {
      if (item === '|') { _appendDivider(container); return; }
      const isSelected = selectedPitchTypes.indexOf(item) !== -1;
      container.appendChild(_createChip(item, function (it) { toggleHitterPitchChip(it); }, isSelected));
    });
  }

  function toggleHitterPitchChip(pt) {
    const isAll = (pt === 'All');
    const idx = selectedPitchTypes.indexOf(pt);

    if (isAll) {
      if (idx === -1) {
        selectedPitchTypes = ['All'];
      }
    } else {
      const allIdx = selectedPitchTypes.indexOf('All');
      if (allIdx !== -1) {
        selectedPitchTypes.splice(allIdx, 1);
      }

      if (idx === -1) {
        selectedPitchTypes.push(pt);
      } else {
        const newIdx = selectedPitchTypes.indexOf(pt);
        if (newIdx !== -1) {
          selectedPitchTypes.splice(newIdx, 1);
        }
      }

      if (selectedPitchTypes.length === 0) {
        selectedPitchTypes = ['All'];
      }
    }

    updateHitterPitchChipVisuals();
  }

  function updateHitterPitchChipVisuals() {
    const container = document.getElementById('pitch-type-chips');
    const chips = container.querySelectorAll('.pitch-chip');
    chips.forEach(function (btn) {
      const pt = btn.getAttribute('data-pitch');
      const color = btn.style.getPropertyValue('--chip-bg');
      if (selectedPitchTypes.indexOf(pt) !== -1) {
        btn.classList.add('selected');
        btn.style.backgroundColor = color;
        btn.style.borderColor = 'transparent';
      } else {
        btn.classList.remove('selected');
        btn.style.backgroundColor = '';
        btn.style.borderColor = '';
      }
    });
  }

  function togglePitchChip(pt, btn) {
    const idx = selectedPitchTypes.indexOf(pt);
    if (idx === -1) {
      selectedPitchTypes.push(pt);
      btn.classList.add('selected');
      btn.style.backgroundColor = btn.style.getPropertyValue('--chip-bg');
      btn.style.borderColor = 'transparent';
    } else {
      selectedPitchTypes.splice(idx, 1);
      btn.classList.remove('selected');
      btn.style.backgroundColor = '';
      btn.style.borderColor = '';
    }
  }

  function setupTabs() {
    document.querySelectorAll('.section-tab').forEach(function (btn) {
      btn.addEventListener('click', function () {
        const section = btn.getAttribute('data-section');
        if (section === 'home') {
          window.location.hash = 'home';
        } else if (section === 'pitchers') {
          navigateToTab('pitcherStats');
        } else if (section === 'hitters') {
          navigateToTab('hitterStats');
        } else if (section === 'abs') {
          showAbs('leaders');
        } else if (section === 'freeagents') {
          navigateToTab('faPitchers');
        } else if (section === 'teammonths') {
          showTeamMonths('stats');
        }
      });
    });

    document.querySelectorAll('.nav-subtabs .tab').forEach(function (tab) {
      tab.addEventListener('click', function () {
        const av = tab.getAttribute('data-absview');
        if (av) { showAbs(av); return; }
        const tv = tab.getAttribute('data-tmview');
        if (tv) { showTeamMonths(tv); return; }
        const tabKey = tab.getAttribute('data-tab');
        if (tabKey) navigateToTab(tabKey);
      });
    });
  }

  function updateVsHandLabels() {
    if (!vsHandSelect) return;
    const opts = vsHandSelect.options;
    const isHitter = isHitterTab(currentTab);
    for (let i = 0; i < opts.length; i++) {
      if (opts[i].value === 'R') opts[i].textContent = isHitter ? 'RHP' : 'RHH';
      if (opts[i].value === 'L') opts[i].textContent = isHitter ? 'LHP' : 'LHH';
    }
  }

  function _getMaxTeamGames() {
    const tg = Aggregator.loaded ? Aggregator.getTeamGamesPlayed() : {};
    let max = 0;
    for (const t in tg) { if (tg[t] > max) max = tg[t]; }
    return max;
  }

  function _resolveMinCount() {
    const val = minCountInput.value;
    if (val === 'Q') {
      // Hitter stats: use per-row _qualified flag (team-specific 3.1 PA/game)
      if (isHitterTab(currentTab) && currentTab !== 'hitterPitch') {
        return 'Q';
      }
      // pitchMetrics (Arsenal): 25 pitches per pitch type — checked BEFORE
      // the generic isPitcherTab branch because pitchMetrics IS a pitcher
      // tab and would otherwise fall through to return 1.
      if (currentTab === 'pitchMetrics') {
        return 25;
      }
      // Other pitcher tabs: IP-based qualification handles the real filter (via minIp='Q')
      if (isPitcherTab(currentTab)) {
        return 1;
      }
      // hitterPitch (vs Pitches): per-pitch-type minimum, in PA as of
      // 2026-08-06. 10 PA is a display convention (the old default was 10
      // pitches, ~2.5 PA), not a measured stabilization point.
      return 10;
    }
    return parseInt(val) || 1;
  }

  function _resolveMinIp() {
    const val = minIpInput.value;
    if (val === 'Q') {
      // Use per-row _qualified flag (team-specific SP/RP thresholds)
      return 'Q';
    }
    return parseFloat(val) || 0;
  }

  // Team view: drop player-identity columns and promote Team to the primary
  // sticky column. Player-level minimum-sample filters don't apply.
  const TEAM_VIEW_DROP_KEYS = { _compare: true, pitcher: true, hitter: true, throws: true, stands: true };
  const _teamColumnsCache = {};
  function teamColumns(tab) {
    if (_teamColumnsCache[tab]) return _teamColumnsCache[tab];
    const out = [];
    COLUMNS[tab].forEach(function (c) {
      if (TEAM_VIEW_DROP_KEYS[c.key]) return;
      if (c.key === 'team') {
        const tc = Object.assign({}, c);
        tc.sticky = true;
        delete tc.stickyIdx;
        tc.align = 'left';
        tc.cls = 'col-pitcher';
        tc.noToggle = true;
        out.push(tc);
      } else {
        out.push(c);
      }
    });
    _teamColumnsCache[tab] = out;
    return out;
  }

  function activeColumns() {
    return viewMode === 'team' ? teamColumns(currentTab) : COLUMNS[currentTab];
  }

  function getFilters() {
    const f = _getFiltersBase();
    f.viewMode = viewMode;
    if (viewMode === 'team') {
      // Player-level sample-size gates don't apply to team totals
      f.minCount = 0;
      f.minSwings = 0;
      f.minIp = 0;
      f.minTbf = 0;
      f.minBip = 0;
      f.minPitcherSwings = 0;
    }
    return f;
  }

  function _getFiltersBase() {
    return {
      team: teamSelect.value,
      pitchTypes: (selectedPitchTypes.length === 0 || (selectedPitchTypes.length === 1 && selectedPitchTypes[0] === 'All')) ? ['all'] : selectedPitchTypes.slice(),
      throws: throwsSelect.value,
      vsHand: vsHandSelect.value,
      minCount: currentTab === 'pitcherStats' ? 0 : _resolveMinCount(),
      minSwings: parseInt(minSwingsInput.value) || 1,
      // Arsenal (pitchMetrics) qualification is per-pitch-type (>=25 pitches),
      // NOT pitcher-level IP qualification — having thrown 25 of a pitch type
      // is enough for that pitch row to qualify regardless of total IP.
      minIp: (currentTab === 'pitcherStats' || currentTab === 'faPitchers' || AAA_FA_TABS[currentTab] === 'pitchers') ? _resolveMinIp() : (isPitcherTab(currentTab) && currentTab !== 'pitchMetrics' && minCountInput.value === 'Q' ? 'Q' : 0),
      minTbf: currentTab === 'pitcherStats' ? (parseInt(minTbfInput.value) || 1) : 0,
      minBip: (currentTab === 'pitcherBattedBall' || currentTab === 'hitterBattedBall') ? (parseInt(minBipInput.value) || 1) : 0,
      minPitcherSwings: currentTab === 'pitcherSwingDecisions' ? (parseInt(minPitcherSwingsInput.value) || 1) : 0,
      search: searchInput.value.trim(),
      dateStart: dateStartInput.value || '',
      dateEnd: dateEndInput.value || '',
      role: document.getElementById('role-filter').value,
      status: document.getElementById('status-filter').value,
    };
  }

  // Columns hidden when viewing ROC (AAA) team data. Audited 2026-07-20
  // against actual ROC null-rates: xwOBA/xwOBAcon (3D-table fill), xRV
  // family (no-arm model), and xWRC+ are POPULATED for ROC now and were
  // unhidden; actual-RV (runValue/rv100 + the RVOE family), arm angle,
  // sprint speed, bat tracking, and per-pitch xBA/xSLG remain blank.
  // Columns with NO data for AAA teams. Audited 2026-07-29 against the live
  // leaderboards: the old pitcher list was entirely stale — the minors
  // Statcast backfill filled armAngle/xIVB/ivbOE/xHB/hbOE (128/128 ROC
  // rows) and supplement xStats filled xBA/xSLG (114/128), while the MiLB
  // RunExp currency fix made the RV/RVOE family valid (RVOE null below its
  // 150-pitch floor, which renders as blank, not a hidden column). This
  // list also silently re-hid columns on every refresh, defeating manual
  // unhides — keep it strictly for genuinely absent data.
  const ROC_HIDDEN_PITCHER = [];
  // Hitters: bat tracking truly absent for AAA (0/18 rows); sprintSpeed
  // nearly absent (5/18). xBA/xSLG (17/18) and runValue/rv100 (18/18) have
  // data and are no longer hidden.
  const ROC_HIDDEN_HITTER = ['batSpeed', 'swingLength', 'attackAngle', 'attackDirection', 'swingPathTilt', 'nCompSwings', 'blastPct', 'idealAAPct', 'squaredUpPct', 'sprintSpeed'];
  const ALL_ROC_HIDDEN = ROC_HIDDEN_PITCHER.concat(ROC_HIDDEN_HITTER);

  // Profile cells for the Free Agents tabs: age and role, on a COPY of the
  // row (the source rows are shared by every tab).
  // The client re-aggregation does not carry `position`, so read it from the
  // shipped hitter rows (built once; any MLB row of the player carries it).
  let _faPosById = null;
  function faPosition(id) {
    if (!_faPosById) {
      _faPosById = {};
      (DataStore.rs.hitterData || []).forEach(function (h) {
        if (h.position && h.mlbId != null && !_faPosById[h.mlbId]) _faPosById[h.mlbId] = h.position;
      });
    }
    return _faPosById[id] || null;
  }
  function faProfile(r) {
    const info = (DataStore.freeAgentInfo || {})[r.mlbId] || {};
    return Object.assign({}, r, {
      faAge: info.age != null ? info.age : null,
      // A role stated by hand in free_agents.json (ROLE_SP in build_free_agents.py) wins over the season's games.
      faRole: r.pitcher ? (info.role || (Utils.seasonIsStarter(r) ? 'SP' : 'RP')) : null,
      position: r.hitter ? (r.position || faPosition(r.mlbId)) : r.position
    });
  }

  // AAA Free Agents tabs: final rows from data/aaa_free_agents.json. Only the simple filters apply (team = the MLB
  // organization he left, throws, role, search, min pitches or PA, min swings); nothing is re-aggregated.
  function refreshAaaFreeAgents(filters) {
    const listKey = STATIC_LIST_OF[currentTab];
    const list = DataStore[listKey];
    if (!list) {
      DataStore.loadStaticList(listKey).then(function () { refresh(); }, function (e) {
        console.error(e);
        Leaderboard.render([], activeColumns(), { teamFilter: filters.team, noLeagueAvg: true });
      });
      return;
    }
    const pit = AAA_FA_TABS[currentTab] === 'pitchers';
    const q = (filters.search || '').toLowerCase();
    const plain = function (t) { return String(t || '').normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase(); };
    const qp = plain(q);
    let data = (list[pit ? 'pitchers' : 'hitters'] || []).filter(function (r) {
      if (filters.team && filters.team !== 'all' && r.team !== filters.team) return false;
      if (pit && filters.throws && filters.throws !== 'all' && r.throws !== filters.throws) return false;
      if (pit && filters.role && filters.role !== 'all' && r.faRole !== filters.role) return false;
      if (qp && plain(pit ? r.pitcher : r.hitter).indexOf(qp) === -1) return false;
      if ((filters.minCount || 0) > 1 && ((pit ? r.count : r.pa) || 0) < filters.minCount) return false;
      if (pit && typeof filters.minIp === 'number' && filters.minIp > 0) {
        // '16.2' is 16 innings and 2 outs
        const p = String(r.ip == null ? '0' : r.ip).split('.');
        if ((parseInt(p[0], 10) || 0) + (parseInt(p[1], 10) || 0) / 3 < filters.minIp) return false;
      }
      if (!pit && (filters.minSwings || 0) > 1 && (r.nSwings || 0) < filters.minSwings) return false;
      return true;
    });
    const columns = activeColumns();
    data = applyRangeFilters(data, columns);
    if (!Leaderboard.currentSort.key) Leaderboard.currentSort = defaultSortFor(currentTab);
    const sortKey = Leaderboard.currentSort.key;
    const col = columns.filter(function (c) { return c.key === sortKey; })[0];
    if (col && col.sortType) {
      const sk = col.sortKey || col.key;
      const dir = Leaderboard.currentSort.dir === 'asc' ? 1 : -1;
      data.sort(function (a, b) {
        const va = a[sk], vb = b[sk];
        if (va === null || va === undefined) { return vb === null || vb === undefined ? 0 : 1; }
        if (vb === null || vb === undefined) return -1;
        if (col.sortType === 'string') return dir * String(va).localeCompare(String(vb));
        return dir * (va - vb);
      });
    }
    allData = data;
    // The pinned row is the average of ALL of Triple-A (the builder computes it), not of the players listed. A list
    // on another ruler names its own row (rule5_misc.json: 'FSL Avg').
    const avgRow = (list.averages || {})[pit ? 'pitchers' : 'hitters'];
    Leaderboard.render(data, columns, { teamFilter: filters.team, throws: filters.throws, role: filters.role,
                                        viewMode: 'player', colorAll: true, avgRow: avgRow || null, avgLabel: list.avgLabel || 'AAA Avg',
                                        noLeagueAvg: !avgRow });
    saveURLState();
  }

  function refresh() {
    // Team by Month draws its own table; a background-data refresh here would
    // re-render the hidden leaderboard and show its pagination bar under it.
    // navigateToTab sets currentSection before it refreshes, so leaving the
    // section still redraws the leaderboard.
    if (currentSection === 'teammonths') return;
    const filters = getFilters();
    if (AAA_FA_TABS[currentTab]) { refreshAaaFreeAgents(filters); return; }
    // A filter that needs the micro data, before that data exists (a deep link
    // with vsHand or dates; the controls themselves are disabled until then).
    // Until 2026-11-29 the table showed the SEASON rows under a control that
    // read "L", with nothing to say so (L2). Say what is happening and render
    // nothing; the heavy-ready callback in init() calls refresh() again.
    const needsMicro = filters.vsHand !== 'all' || !!filters.dateStart || !!filters.dateEnd;
    if (needsMicro && !Aggregator.loaded) {
      setDataBanner((DataStore.heavyFailed || microSettled) ? HEAVY_FAIL_TEXT : 'Loading the full data for this filter\u2026');
      return;
    }
    // One line for whatever background data is missing for good; none otherwise.
    setDataBanner((DataStore.heavyFailed || (microSettled && !Aggregator.loaded)) ? HEAVY_FAIL_TEXT
                  : (DataStore.tablesFailed ? TABLES_FAIL_TEXT : null));
    let dataTab = TAB_DATA[currentTab] || 'pitcher';

    const hasPitchTypeFilter = selectedPitchTypes.length > 0 && !(selectedPitchTypes.length === 1 && selectedPitchTypes[0] === 'All');

    if ((currentTab === 'pitcherSwingDecisions' || currentTab === 'pitcherBattedBall') && hasPitchTypeFilter) {
      dataTab = 'pitch';
    }
    if ((currentTab === 'hitterBattedBall' || currentTab === 'hitterSwingDecisions') && hasPitchTypeFilter) {
      dataTab = 'hitterPitch';
    }

    // Only pitcherData ships in data_core; every other table arrives moments
    // later in data_tables. Team view needs them too — the Aggregator merges
    // the pre-aggregated rows in for team totals — so gate on that as well.
    // Re-runs itself once the chunk lands; the leaderboard keeps whatever it
    // was showing until then rather than flashing an empty table.
    if ((dataTab !== 'pitcher' || filters.viewMode === 'team') && !DataStore.tablesReady) {
      if (DataStore.tablesFailed) {
        // This tab can never render. Do not leave the previous tab's rows under
        // its name: empty the body and say why (L3).
        ['table-body', 'table-pinned-body'].forEach(function (id) {
          var el = document.getElementById(id);
          if (el) el.innerHTML = '';
        });
        setDataBanner(TABLES_FAIL_TEXT);
        return;
      }
      DataStore.whenTables(function () { refresh(); });
      return;
    }

    // ROC column visibility: hide columns that have no data for AAA teams
    const rocTeamsRefresh = (DataStore.metadata && DataStore.metadata.rocTeams) || [];
    const isROCTeam = rocTeamsRefresh.indexOf(filters.team) !== -1;

    ALL_ROC_HIDDEN.forEach(function (k) {
      if (Leaderboard._rocHidden && Leaderboard._rocHidden[k]) {
        delete Leaderboard.hiddenColumns[k];
      }
    });
    Leaderboard._rocHidden = {};

    if (isROCTeam) {
      const toHide = isPitcherTab(currentTab) ? ROC_HIDDEN_PITCHER : ROC_HIDDEN_HITTER;
      toHide.forEach(function (k) {
        Leaderboard.hiddenColumns[k] = true;
        Leaderboard._rocHidden[k] = true;
      });
    }

    // Hide bat tracking tab for ROC (no bat tracking data for AAA)
    const batTrackingTab = document.querySelector('.tab[data-tab="hitterBatTracking"]');
    if (batTrackingTab) {
      batTrackingTab.style.display = isROCTeam ? 'none' : '';
    }
    // If on bat tracking tab and ROC selected, switch to hitterStats
    if (isROCTeam && currentTab === 'hitterBatTracking') {
      navigateToTab('hitterStats');
      return;
    }

    // vs Hand needs the hand-split file (pipeline/splits.py) before the
    // aggregation runs; load it once, then re-render. A failed load renders
    // with the split-only columns blank (Aggregator), and says so.
    if (filters.vsHand && filters.vsHand !== 'all' && !DataStore.handSplits) {
      DataStore.loadHandSplits().then(function () { refresh(); }, function (e) {
        console.error('Hand splits failed to load; split-only columns stay blank:', e);
        DataStore.handSplits = {};
        refresh();
      });
      return;
    }

    // Free Agents tabs: the Role filter reads the tab's own role cell (faRole, which a stated role can set), so the
    // season-games role filter stays off upstream and the filter runs after faProfile below.
    const faRoleFilter = (FA_TABS[currentTab] && filters.role && filters.role !== 'all') ? filters.role : null;
    let data = DataStore.getFilteredDataV2(dataTab, faRoleFilter ? Object.assign({}, filters, { role: 'all' }) : filters);
    const columns = activeColumns();

    // Free Agents: a player filter on top of every other filter. The league
    // row below is built from its own unfiltered call, so it stays league.
    if (filters.status === 'fa' && viewMode !== 'team') {
      if (!DataStore.freeAgentIds) {
        DataStore.loadFreeAgents().then(function () { refresh(); }, function (e) {
          console.error(e);
          const sel = document.getElementById('status-filter');
          sel.value = 'all';
          sel.title = 'Free-agent list failed to load';
          refresh();
        });
        return;
      }
      const faIds = DataStore.freeAgentIds;
      data = data.filter(function (r) { return faIds[r.mlbId] === true; });
      if (currentTab === 'faHitters') {
        // A pitcher who batted has a hitter row but no hitter projection (Mikolas, 1 PA).
        data = data.filter(function (r) { return r.hpWAR_unit != null; });
      }
      if (FA_TABS[currentTab]) data = data.map(faProfile);
      if (faRoleFilter) data = data.filter(function (r) { return !r.pitcher || r.faRole === faRoleFilter; });
    }

    data = applyRangeFilters(data, columns);

    if (!Leaderboard.currentSort.key) {
      Leaderboard.currentSort = defaultSortFor(currentTab);
    }

    const sortKey = Leaderboard.currentSort.key;
    let col = null;
    for (let i = 0; i < columns.length; i++) {
      if (columns[i].key === sortKey) { col = columns[i]; break; }
    }

    if (col && col.sortType) {
      const sk = col.sortKey || col.key;
      const dir = Leaderboard.currentSort.dir === 'asc' ? 1 : -1;
      data.sort(function (a, b) {
        const va = a[sk], vb = b[sk];
        if (va === null || va === undefined) { return vb === null || vb === undefined ? 0 : 1; }
        if (vb === null || vb === undefined) return -1;
        if (col.sortType === 'string') return dir * String(va).localeCompare(String(vb));
        return dir * (va - vb);
      });
    }

    allData = data;

    // Compute league-wide data (all teams) for league avg row
    // Keep contextual filters (vsHand, throws, role) but strip display thresholds
    const leagueFilters = {};
    for (const fk in filters) leagueFilters[fk] = filters[fk];
    leagueFilters.team = 'all';
    leagueFilters.minCount = 1;
    leagueFilters.minIp = 0;
    leagueFilters.minTbf = 0;
    leagueFilters.minPitcherSwings = 0;
    leagueFilters.minBip = 0;
    leagueFilters.minSwings = 0;
    delete leagueFilters.dateStart;
    delete leagueFilters.dateEnd;
    delete leagueFilters.search;
    let leagueData = DataStore.getFilteredDataV2(dataTab, leagueFilters);

    Leaderboard.render(data, columns, {
      teamFilter: filters.team,
      leagueData: leagueData,
      pitchTypes: filters.pitchTypes,
      vsHand: filters.vsHand,
      throws: filters.throws,
      role: filters.role,
      viewMode: viewMode,
      colorAll: filters.status === 'fa' && viewMode !== 'team',
    });
    saveURLState();
  }

  function setupToolbar() {
    (function () {
      const compactBtn = document.getElementById('compact-toggle');
      if (!compactBtn) return;
      // Storage throws when the browser blocks site data. This runs inside the
      // load chain, so an unguarded read sent the visitor to "Error loading
      // data" with the data loaded (SITE_LOAD_STATES.md, L5). Compact mode is a
      // convenience: without storage it lasts for the page.
      var savedCompact = null;
      try { savedCompact = window.localStorage.getItem('compactMode'); } catch (e) { savedCompact = null; }
      if (savedCompact === '1') {
        document.body.classList.add('compact');
        compactBtn.classList.add('active');
      }
      compactBtn.addEventListener('click', function () {
        document.body.classList.toggle('compact');
        const on = document.body.classList.contains('compact');
        compactBtn.classList.toggle('active', on);
        try { window.localStorage.setItem('compactMode', on ? '1' : '0'); } catch (e) { /* storage blocked: the choice lasts for this page */ }
      });
    })();

    document.getElementById('export-csv-btn').addEventListener('click', function () {
      const visCols = Leaderboard.getVisibleColumns(activeColumns(), allData).filter(function (c) {
        return c.key !== '_rank' && !c.isCompare;
      });
      const csv = Utils.toCSV(allData, visCols);
      Utils.downloadFile(csv, 'leaderboard_' + currentTab + '.csv');
      const btn = document.getElementById('export-csv-btn');
      const orig = btn.textContent;
      btn.textContent = 'Downloaded!';
      setTimeout(function () { btn.textContent = orig; }, 1500);
    });

    document.getElementById('copy-clipboard-btn').addEventListener('click', function () {
      const visCols = Leaderboard.getVisibleColumns(activeColumns(), allData).filter(function (c) {
        return c.key !== '_rank' && !c.isCompare;
      });
      const tsv = Utils.toTSV(allData, visCols);
      Utils.copyToClipboard(tsv);
      const btn = document.getElementById('copy-clipboard-btn');
      const orig = btn.textContent;
      btn.textContent = 'Copied!';
      setTimeout(function () { btn.textContent = orig; }, 1500);
    });
  }

  function setupPagination() {
    document.getElementById('page-prev').addEventListener('click', function () {
      if (Leaderboard.currentPage > 1) {
        Leaderboard.currentPage--;
        Leaderboard.keyboardFocusIndex = -1;
        refresh();
        scrollTableToTop();
      }
    });

    document.getElementById('page-next').addEventListener('click', function () {
      Leaderboard.currentPage++;
      Leaderboard.keyboardFocusIndex = -1;
      refresh();
      scrollTableToTop();
    });

    document.getElementById('page-size').addEventListener('change', function () {
      Leaderboard.pageSize = parseInt(this.value) || 0;
      Leaderboard.currentPage = 1;
      Leaderboard.keyboardFocusIndex = -1;
      refresh();
    });
  }

  function scrollTableToTop() {
    const container = document.getElementById('table-container');
    if (container) {
      container.scrollTop = 0;
      container.scrollLeft = 0;
    }
  }

  function setupSidePanel() {
    window.App = window.App || {};

    App.openSidePanel = function (name, team, hand, rowData) {
      document.getElementById('panel-pitcher-name').textContent = name;
      const info = [];
      if (team) info.push(team);
      if (isHitterTab(currentTab)) {
        if (hand) info.push(hand === 'R' ? 'RHH' : hand === 'L' ? 'LHH' : hand === 'S' ? 'Switch' : hand);
      } else {
        if (hand) info.push(hand === 'R' ? 'RHP' : 'LHP');
      }
      document.getElementById('panel-pitcher-info').textContent = info.join(' | ');

      sidePanel.classList.add('open');
      panelOverlay.classList.add('visible');

      const chartContainer = sidePanel.querySelector('.chart-container');

      if (isHitterTab(currentTab)) {
        if (chartContainer) chartContainer.style.display = 'none';
        ScatterChart.destroy();
        buildHitterPanelTable(name, team);
      } else {
        if (chartContainer) chartContainer.style.display = '';
        // Movement chart reads window.PITCH_DETAILS synchronously; pull this
        // pitcher's shard first (no-op once cached).
        DataStore.ensurePitchDetails(name + '|' + team).then(function () {
          ScatterChart.render(name, team);
        });
        buildPanelMetricsTable(name, team);
      }
    };

    App.closeSidePanel = function () {
      sidePanel.classList.remove('open');
      panelOverlay.classList.remove('visible');
      ScatterChart.destroy();
      const chartContainer = sidePanel.querySelector('.chart-container');
      if (chartContainer) chartContainer.style.display = '';
      const active = document.querySelectorAll('.active-row');
      for (let i = 0; i < active.length; i++) active[i].classList.remove('active-row');
    };

    panelClose.addEventListener('click', App.closeSidePanel);
    panelOverlay.addEventListener('click', App.closeSidePanel);
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') {
        // Close compare modal if open
        const cm = document.getElementById('compare-modal');
        if (cm && cm.style.display !== 'none') {
          cm.style.display = 'none';
          return;
        }
        App.closeSidePanel();
      }
    });

  }

  function buildPanelMetricsTable(pitcherName, team) {
    const container = document.getElementById('panel-metrics-table');
    container.innerHTML = '';

    // pitchData rides in data_tables, which can still be in flight if the
    // panel is opened in the first moments. Without this the table would
    // silently render empty (the rows just aren't there yet) instead of
    // filling in when the chunk lands.
    if (!DataStore.tablesReady) {
      DataStore.whenTables(function () { buildPanelMetricsTable(pitcherName, team); });
      return;
    }

    const pitchData = DataStore.pitchData;
    if (!pitchData) return;

    const pitcherRows = pitchData.filter(function (r) { return r.pitcher === pitcherName && r.team === team; });
    if (pitcherRows.length === 0) return;

    pitcherRows.sort(function (a, b) { return (b.usagePct || 0) - (a.usagePct || 0); });

    const metricCols = [
      { key: 'pitchType', label: 'Pitch', format: function (v) { return v; } },
      { key: 'usagePct', label: 'Usage', format: Utils.formatPct },
      { key: 'velocity', label: 'Velo', format: Utils.formatDecimal(1) },
      { key: 'maxVelo', label: 'Max Velo', format: Utils.formatDecimal(1) },
      { key: 'spinRate', label: 'Spin', format: Utils.formatInt },
      { key: 'indVertBrk', label: 'IVB', format: Utils.formatDecimal(1) },
      { key: 'horzBrk', label: 'HB', format: Utils.formatDecimal(1) },
      { key: 'strikePct', label: 'Strike%', format: Utils.formatPct },
      { key: 'swStrPct', label: 'Whiff%', format: Utils.formatPct },
      // Same keys and whole-number format as the pitch leaderboard columns.
      { key: 'stuffScore', label: 'Stuff+', format: Utils.formatInt },
      { key: 'locPlus', label: 'Loc+', format: Utils.formatInt },
    ];

    const table = document.createElement('table');
    const thead = document.createElement('thead');
    const headerTr = document.createElement('tr');
    metricCols.forEach(function (mc) {
      const th = document.createElement('th');
      th.textContent = mc.label;
      if (mc.key === 'pitchType') th.style.textAlign = 'left';
      headerTr.appendChild(th);
    });
    thead.appendChild(headerTr);
    table.appendChild(thead);

    const tbody = document.createElement('tbody');
    pitcherRows.forEach(function (row) {
      const tr = document.createElement('tr');
      metricCols.forEach(function (mc) {
        const td = document.createElement('td');
        if (mc.key === 'pitchType') {
          const badge = Utils.createPitchBadge(row[mc.key], false);
          td.appendChild(badge);
          td.style.textAlign = 'left';
        } else {
          td.textContent = mc.format(row[mc.key]);
        }
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    container.appendChild(table);
  }

  function buildHitterPanelTable(hitterName, team) {
    const container = document.getElementById('panel-metrics-table');
    container.innerHTML = '';

    const details = window.HITTER_PITCH_DETAILS;
    const key = hitterName + '|' + (team || '');
    if (!details || !details[key]) return;

    const ptData = details[key];
    if (ptData.length === 0) return;

    const statCols = [
      { key: 'pitchType', label: 'Pitch', format: function (v) { return v; } },
      { key: 'count', label: '#', format: Utils.formatInt },
      { key: 'swingPct', label: 'Swing%', format: Utils.formatPct },
      { key: 'whiffPct', label: 'Whiff%', format: Utils.formatPct },
      { key: 'avgEVAll', label: 'Avg EV', format: Utils.formatDecimal(1) },
    ];

    // Group individual pitch rows by category
    const CATS = Aggregator.PITCH_CATEGORIES;
    const CAT_ORDER = ['Hard', 'Breaking', 'Offspeed'];
    const catGroups = {};
    for (let ci = 0; ci < CAT_ORDER.length; ci++) catGroups[CAT_ORDER[ci]] = [];

    ptData.forEach(function (row) {
      for (const cat in CATS) {
        if (CATS[cat].indexOf(row.pitchType) !== -1) {
          catGroups[cat].push(row);
          break;
        }
      }
    });

    // Compute weighted category summaries
    function computeCategorySummary(catRows, catName) {
      let totalCount = 0, sumSwings = 0, sumWhiffs = 0, sumEV = 0, nEV = 0;
      catRows.forEach(function (r) {
        const cnt = r.count || 0;
        totalCount += cnt;
        if (r.swingPct != null) sumSwings += (r.swingPct * cnt);
        if (r.whiffPct != null) {
          const swings = r.nSwings || (r.swingPct != null ? r.swingPct * cnt : 0);
          sumWhiffs += (r.whiffPct * swings);
        }
        if (r.avgEVAll != null && r.nBip) { sumEV += r.avgEVAll * r.nBip; nEV += r.nBip; }
      });
      return {
        pitchType: catName,
        count: totalCount,
        swingPct: totalCount > 0 ? sumSwings / totalCount : null,
        whiffPct: sumSwings > 0 ? sumWhiffs / sumSwings : null,
        avgEVAll: nEV > 0 ? sumEV / nEV : null
      };
    }

    const table = document.createElement('table');
    const thead = document.createElement('thead');
    const headerTr = document.createElement('tr');
    statCols.forEach(function (mc) {
      const th = document.createElement('th');
      th.textContent = mc.label;
      if (mc.key === 'pitchType') th.style.textAlign = 'left';
      headerTr.appendChild(th);
    });
    thead.appendChild(headerTr);
    table.appendChild(thead);

    const tbody = document.createElement('tbody');

    // Render category rows with expand/collapse
    CAT_ORDER.forEach(function (catName) {
      const catRows = catGroups[catName];
      if (catRows.length === 0) return;
      catRows.sort(function (a, b) { return (b.count || 0) - (a.count || 0); });

      const summary = computeCategorySummary(catRows, catName);
      let expanded = false;
      const subRowEls = [];

      // Category row
      const tr = document.createElement('tr');
      tr.className = 'category-row';
      tr.style.cursor = 'pointer';
      statCols.forEach(function (mc) {
        const td = document.createElement('td');
        if (mc.key === 'pitchType') {
          const indicator = document.createElement('span');
          indicator.className = 'expand-indicator';
          indicator.textContent = '\u25B6';
          td.appendChild(indicator);
          const badge = Utils.createCategoryBadge(catName, false);
          td.appendChild(badge);
          td.style.textAlign = 'left';
        } else {
          td.textContent = mc.format(summary[mc.key]);
        }
        tr.appendChild(td);
      });

      tr.addEventListener('click', function () {
        expanded = !expanded;
        const ind = tr.querySelector('.expand-indicator');
        if (ind) ind.textContent = expanded ? '\u25BC' : '\u25B6';

        if (expanded && subRowEls.length === 0) {
          const nextSibling = tr.nextSibling;
          catRows.forEach(function (row) {
            const subTr = document.createElement('tr');
            subTr.className = 'sub-row';
            statCols.forEach(function (mc) {
              const td = document.createElement('td');
              if (mc.key === 'pitchType') {
                td.style.paddingLeft = '24px';
                const badge = Utils.createPitchBadge(row[mc.key], false);
                td.appendChild(badge);
                td.style.textAlign = 'left';
              } else {
                td.textContent = mc.format(row[mc.key]);
              }
              subTr.appendChild(td);
            });
            tbody.insertBefore(subTr, nextSibling);
            subRowEls.push(subTr);
          });
        } else {
          for (let s = 0; s < subRowEls.length; s++) {
            subRowEls[s].style.display = expanded ? '' : 'none';
          }
        }
      });

      tbody.appendChild(tr);
    });

    table.appendChild(tbody);
    container.appendChild(table);
  }

  function setupCompareModal() {
    window.App = window.App || {};

    App.updateCompareButton = function () {
      const list = Leaderboard.getCompareList();
      const btn = document.getElementById('compare-btn');
      btn.textContent = list.length > 0 ? 'Compare (' + list.length + ')' : 'Compare';
      btn.disabled = list.length < 2;
    };

    document.getElementById('compare-btn').addEventListener('click', function () {
      const list = Leaderboard.getCompareList();
      if (list.length < 2) return;
      const modal = document.getElementById('compare-modal');
      modal.style.display = '';
      // list is already 'Name|TEAM' keys — fetch every shard, then draw once.
      DataStore.ensurePitchDetails(list).then(function () {
        ScatterChart.renderCompare(list);
      });
    });

    document.getElementById('compare-close').addEventListener('click', function () {
      document.getElementById('compare-modal').style.display = 'none';
      ScatterChart.destroyCompare();
    });
  }

  function setupPercentileTooltips() {
    const tooltip = document.getElementById('pctl-tooltip');
    const tbody = document.getElementById('table-body');

    tbody.addEventListener('mouseover', function (e) {
      const td = e.target.closest('td[data-pctl]');
      if (!td) { tooltip.classList.remove('visible'); return; }
      const tr = td.closest('tr');
      if (tr && tr.classList.contains('league-avg-row')) { tooltip.classList.remove('visible'); return; }
      const pctl = td.getAttribute('data-pctl');
      const label = td.getAttribute('data-col-label');
      const colKey = td.getAttribute('data-col-key');

      let text = pctl + 'th percentile';
      const runs100 = td.getAttribute('data-runs100');
      if (runs100 !== null) {
        // toFixed keeps the '-' on negatives and adds no '+' on positives
        // (house number-format rule).
        // Pitcher+'s slope is predictive (next-season xRV/100 on this-season
        // Pitcher+), so it reads 'expected' where Pitching+ reads 'vs avg'.
        text += ' · ' + parseFloat(runs100).toFixed(2) + ' runs/100 '
              + (colKey === 'pitcherPlus' ? 'expected' : 'vs avg');
      }
      if (td.getAttribute('data-low-support')) {
        text += ' · low model support (unusual profile, score less certain)';
      }
      tooltip.textContent = text;
      tooltip.classList.add('visible');
    });

    tbody.addEventListener('mousemove', function (e) {
      if (tooltip.classList.contains('visible')) {
        tooltip.style.left = (e.clientX + 12) + 'px';
        tooltip.style.top = (e.clientY - 30) + 'px';
      }
    });

    tbody.addEventListener('mouseout', function (e) {
      if (!e.target.closest('td[data-pctl]')) {
        tooltip.classList.remove('visible');
      }
    });
  }

  function setupScrollHints() {
    const bars = document.querySelectorAll('.nav-sections, .nav-subtabs');
    bars.forEach(function (el) {
      el.classList.add('scroll-hint');
      function update() {
        el.classList.toggle('sh-left', el.scrollLeft > 2);
        el.classList.toggle('sh-right', el.scrollLeft + el.clientWidth < el.scrollWidth - 2);
      }
      el.addEventListener('scroll', update, { passive: true });
      // ResizeObserver also fires when a hidden subtab bar is shown on a
      // section switch (size goes 0 -> real), so hints stay correct there.
      if (typeof ResizeObserver !== 'undefined') {
        new ResizeObserver(update).observe(el);
      } else {
        window.addEventListener('resize', update);
      }
      update();
    });
  }

  // Touch has no hover: tapping a percentile row (player page / side panel)
  // shows the circle's title text in the shared fixed tooltip. Desktop clicks
  // do the same, which just duplicates the native title — harmless.
  function setupPctlTapTooltips() {
    const tooltip = document.getElementById('pctl-tooltip');
    let hideTimer = null;
    document.addEventListener('click', function (e) {
      const row = e.target.closest('.pctl-row');
      if (!row) {
        // Leaderboard cells keep their own hover handlers; don't fight them.
        if (!e.target.closest('td[data-pctl]')) tooltip.classList.remove('visible');
        return;
      }
      const circle = row.querySelector('.pctl-circle');
      if (!circle) return;
      // Some render paths (per-pitch xRV rows) set no title on qualified
      // circles — fall back to the percentile the circle displays.
      let text = circle.title;
      if (!text) {
        const pct = parseInt(circle.textContent, 10);
        if (isNaN(pct)) return;
        text = Utils.ordinal(pct) + ' percentile';
      }
      tooltip.textContent = text;
      tooltip.classList.add('visible');
      const x = Math.max(8, Math.min(e.clientX + 12, window.innerWidth - tooltip.offsetWidth - 8));
      const y = Math.max(8, e.clientY - 34);
      tooltip.style.left = x + 'px';
      tooltip.style.top = y + 'px';
      if (hideTimer) clearTimeout(hideTimer);
      hideTimer = setTimeout(function () { tooltip.classList.remove('visible'); }, 2600);
    });
  }

  function setupKeyboardNav() {
    document.addEventListener('keydown', function (e) {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA') return;

      const tbody = document.getElementById('table-body');
      const rows = tbody.querySelectorAll('tr.clickable-row');
      if (rows.length === 0) return;

      if (e.key === 'ArrowDown') {
        e.preventDefault();
        Leaderboard.keyboardFocusIndex = Math.min(Leaderboard.keyboardFocusIndex + 1, rows.length - 1);
        updateKeyboardFocus(rows);
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        Leaderboard.keyboardFocusIndex = Math.max(Leaderboard.keyboardFocusIndex - 1, 0);
        updateKeyboardFocus(rows);
      } else if (e.key === 'Enter' && Leaderboard.keyboardFocusIndex >= 0) {
        e.preventDefault();
        rows[Leaderboard.keyboardFocusIndex].click();
      }
    });
  }

  function updateKeyboardFocus(rows) {
    for (let i = 0; i < rows.length; i++) {
      rows[i].classList.toggle('keyboard-focus', i === Leaderboard.keyboardFocusIndex);
    }
    if (Leaderboard.keyboardFocusIndex >= 0 && rows[Leaderboard.keyboardFocusIndex]) {
      rows[Leaderboard.keyboardFocusIndex].scrollIntoView({ block: 'nearest' });
    }
  }

  function setupRangeFilters() {
    const btn = document.getElementById('range-filter-btn');
    const panel = document.getElementById('range-filter-panel');

    btn.addEventListener('click', function (e) {
      e.stopPropagation();
      panel.classList.toggle('open');
      if (panel.classList.contains('open')) {
        buildRangeFilterPanel();
      }
    });

    document.addEventListener('click', function (e) {
      if (!panel.contains(e.target) && e.target !== btn) {
        panel.classList.remove('open');
      }
    });
  }

  function isPercentageColumn(col) {
    return col.format === Utils.formatPct;
  }

  function buildRangeFilterPanel() {
    const panel = document.getElementById('range-filter-panel');
    panel.innerHTML = '';

    const columns = activeColumns();
    let currentGroup = '';

    columns.forEach(function (col) {
      if (col.sortType !== 'numeric') return;
      if (col.key === '_rank' || col.isCompare) return;

      if (col.group && col.group !== currentGroup) {
        currentGroup = col.group;
        const groupLabel = document.createElement('div');
        groupLabel.className = 'range-filter-group-label';
        groupLabel.textContent = currentGroup.charAt(0).toUpperCase() + currentGroup.slice(1);
        panel.appendChild(groupLabel);
      }

      const row = document.createElement('div');
      row.className = 'range-filter-row';

      const label = document.createElement('span');
      label.className = 'rf-label';
      label.textContent = col.label;
      row.appendChild(label);

      const existing = columnRangeFilters[col.key] || {};
      const isPct = isPercentageColumn(col);

      const minInput = document.createElement('input');
      minInput.type = 'number';
      minInput.placeholder = 'Min';
      minInput.step = 'any';
      if (existing.min !== null && existing.min !== undefined) {
        minInput.value = isPct ? (existing.min * 100) : existing.min;
      }

      const sep = document.createElement('span');
      sep.className = 'rf-sep';
      sep.textContent = '–';

      const maxInput = document.createElement('input');
      maxInput.type = 'number';
      maxInput.placeholder = 'Max';
      maxInput.step = 'any';
      if (existing.max !== null && existing.max !== undefined) {
        maxInput.value = isPct ? (existing.max * 100) : existing.max;
      }

      row.appendChild(minInput);
      row.appendChild(sep);
      row.appendChild(maxInput);
      panel.appendChild(row);

      let debounceTimer = null;
      function onInput() {
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(function () {
          let minVal = minInput.value !== '' ? parseFloat(minInput.value) : null;
          let maxVal = maxInput.value !== '' ? parseFloat(maxInput.value) : null;

          if (isPct) {
            if (minVal !== null) minVal = minVal / 100;
            if (maxVal !== null) maxVal = maxVal / 100;
          }

          if (minVal === null && maxVal === null) {
            delete columnRangeFilters[col.key];
          } else {
            columnRangeFilters[col.key] = { min: minVal, max: maxVal };
          }

          updateRangeFilterBadge();
          Leaderboard.currentPage = 1;
          refresh();
        }, 200);
      }

      minInput.addEventListener('input', onInput);
      maxInput.addEventListener('input', onInput);
    });

    const actions = document.createElement('div');
    actions.className = 'range-filter-actions';
    const clearBtn = document.createElement('button');
    clearBtn.className = 'rf-clear-btn';
    clearBtn.textContent = 'Clear All';
    clearBtn.addEventListener('click', function () {
      columnRangeFilters = {};
      updateRangeFilterBadge();
      buildRangeFilterPanel(); // rebuild to clear inputs
      Leaderboard.currentPage = 1;
      refresh();
    });
    actions.appendChild(clearBtn);
    panel.appendChild(actions);
  }

  function applyRangeFilters(data, columns) {
    const keys = Object.keys(columnRangeFilters);
    if (keys.length === 0) return data;

    return data.filter(function (row) {
      for (let i = 0; i < keys.length; i++) {
        const key = keys[i];
        const filter = columnRangeFilters[key];
        const val = row[key];

        if (val === null || val === undefined) return false;

        if (filter.min !== null && val < filter.min) return false;
        if (filter.max !== null && val > filter.max) return false;
      }
      return true;
    });
  }

  function updateRangeFilterBadge() {
    const badge = document.getElementById('range-filter-badge');
    const count = Object.keys(columnRangeFilters).length;
    if (count > 0) {
      badge.textContent = count;
      badge.style.display = '';
    } else {
      badge.style.display = 'none';
    }
  }

  function setupColumnSettings() {
    const btn = document.getElementById('col-settings-btn');
    const panel = document.getElementById('col-settings-panel');

    btn.addEventListener('click', function (e) {
      e.stopPropagation();
      panel.classList.toggle('open');
      if (panel.classList.contains('open')) {
        buildColumnSettingsPanel();
      }
    });

    document.addEventListener('click', function (e) {
      if (!panel.contains(e.target) && e.target !== btn) {
        panel.classList.remove('open');
      }
    });
  }

  function buildColumnSettingsPanel() {
    const panel = document.getElementById('col-settings-panel');
    panel.innerHTML = '';

    const columns = activeColumns();
    let currentGroup = '';

    columns.forEach(function (col) {
      if (col.noToggle) return;

      if (col.group && col.group !== currentGroup) {
        currentGroup = col.group;
        const groupLabel = document.createElement('div');
        groupLabel.className = 'col-settings-group-label';
        groupLabel.textContent = currentGroup.charAt(0).toUpperCase() + currentGroup.slice(1);
        panel.appendChild(groupLabel);
      }

      const label = document.createElement('label');
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.checked = !Leaderboard.hiddenColumns[col.key];
      cb.addEventListener('change', function () {
        if (cb.checked) {
          delete Leaderboard.hiddenColumns[col.key];
        } else {
          Leaderboard.hiddenColumns[col.key] = true;
        }
        refresh();
      });
      label.appendChild(cb);
      label.appendChild(document.createTextNode(' ' + col.label));
      panel.appendChild(label);
    });
  }

  function saveURLState() {
    if (PlayerPage.isOpen) return;
    // The background-data refresh() would otherwise overwrite the Team by
    // Month hash with the hidden leaderboard's route.
    if (currentSection === 'teammonths') return;
    // Same for the home page: the heavy-ready refresh() ran this while home was
    // showing and replaced an empty or #home hash with #pitchers/stats?sort=...,
    // so a reload of the home page landed on the pitcher board (found 2026-11-29).
    if (currentSection === 'home') return;
    const route = TAB_ROUTE[currentTab] || 'pitchers/stats';
    const parts = [];
    if (viewMode === 'team' || pendingTeamView) parts.push('view=team');
    if (teamSelect.value !== 'all') parts.push('team=' + teamSelect.value);
    if (throwsSelect.value !== 'all') parts.push('throws=' + throwsSelect.value);
    if (vsHandSelect.value !== 'all') parts.push('vsHand=' + vsHandSelect.value);
    if (minCountInput.value !== 'Q') parts.push('min=' + minCountInput.value);
    if (searchInput.value) parts.push('search=' + encodeURIComponent(searchInput.value));
    if (Leaderboard.currentSort.key) parts.push('sort=' + Leaderboard.currentSort.key);
    if (Leaderboard.currentSort.dir) parts.push('dir=' + Leaderboard.currentSort.dir);
    if (Leaderboard.currentPage > 1) parts.push('page=' + Leaderboard.currentPage);
    if (dateStartInput.value) parts.push('dateStart=' + dateStartInput.value);
    if (dateEndInput.value) parts.push('dateEnd=' + dateEndInput.value);
    if (selectedPitchTypes.length > 0) parts.push('pitch=' + selectedPitchTypes.join(','));
    var roleVal = document.getElementById('role-filter').value;
    if (roleVal && roleVal !== 'all') parts.push('role=' + roleVal);
    if (document.getElementById('status-filter').value === 'fa') parts.push('fa=1');
    const hash = route + (parts.length > 0 ? '?' + parts.join('&') : '');
    if (window.location.hash !== '#' + hash) {
      history.replaceState(null, '', '#' + hash);
    }
  }


  init();
})();
