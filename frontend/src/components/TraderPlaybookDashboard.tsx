import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  fetchViopDecisionRadar,
  ViopSwingItem,
  ViopSwingBacktestItem,
  ViopTacticalItem,
} from '../api/client';
import { formatTL } from '../utils/formatters';
import {
  Clock,
  TrendingUp,
  TrendingDown,
  ShieldAlert,
  AlertTriangle,
  CheckCircle2,
  Scale,
  History,
  ChevronDown,
  ChevronUp,
  Activity,
} from 'lucide-react';

interface TraderPlaybookDashboardProps {
  onSelectSymbol: (symbol: string, tab?: 'candles' | 'tertip' | 'opportunities' | 'multihorizon') => void;
  currentTradeDate?: string;
}

export const TraderPlaybookDashboard: React.FC<TraderPlaybookDashboardProps> = ({
  onSelectSymbol,
  currentTradeDate,
}) => {
  const [showAllTactical, setShowAllTactical] = useState(false);
  const [showAllSwing, setShowAllSwing] = useState(false);
  const [showAuditTrack, setShowAuditTrack] = useState(false);
  const [useAplusTriggers, setUseAplusTriggers] = useState(true);

  const { data, isLoading } = useQuery({
    queryKey: ['viop-decision-radar', currentTradeDate],
    queryFn: () => fetchViopDecisionRadar(currentTradeDate),
    staleTime: 60 * 1000,
    refetchOnWindowFocus: false,
  });

  if (isLoading) {
    return (
      <div className="flex items-center justify-center h-64 text-slate-400 font-mono text-sm">
        Loading Daily Trading Plan...
      </div>
    );
  }

  if (!data || data.status !== 'ok' || !data.macro) {
    return (
      <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-6 text-slate-400 text-sm">
        No VIOP decision data available yet. Run <code>scripts/run_viop_gold.py</code> to generate today&apos;s plan.
      </div>
    );
  }

  const macro = data.macro;
  const tacticalAll: ViopTacticalItem[] = data.tactical_1130 || [];
  const tacticalShown = showAllTactical ? tacticalAll : tacticalAll.slice(0, 10);

  const swing10All: ViopSwingItem[] = data.swing_10d || [];
  const swing10Actionable = swing10All.filter((s) => s.conviction_tier !== 'WAIT');
  const swing10Shown = showAllSwing ? swing10All : swing10Actionable;
  const backtest10: ViopSwingBacktestItem[] = data.swing_10d_backtest || [];

  const audited1130Aplus = tacticalAll[0]?.audited_90d_aplus_hit_pct;
  const audited1130High = tacticalAll[0]?.audited_90d_high_hit_pct;
  const audited10dHr = swing10Actionable[0]?.audited_90d_hit_rate_pct;
  const audited10dRet = swing10Actionable[0]?.audited_90d_avg_ret_pct;
  const champ10d = swing10All[0]?.champion_model || 'Ensemble';

  const regimeMeta: Record<string, { label: string; hint: string; cls: string }> = {
    UNHEDGED_RISK_ON: {
      label: 'Risk-On (BofA Unhedged Buying)',
      hint: 'BofA buying both Spot and F_XU030 — favors long setups.',
      cls: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
    },
    UNHEDGED_RISK_OFF: {
      label: 'Risk-Off (BofA Unhedged Selling)',
      hint: 'BofA selling both Spot and F_XU030 — favors short/defensive setups.',
      cls: 'bg-rose-500/15 text-rose-300 border-rose-500/40',
    },
    HEDGED_ARB: {
      label: 'Hedged Index Arb (Mixed)',
      hint: 'BofA is hedging Spot against F_XU030 — rely on 11:30 price confirmation.',
      cls: 'bg-amber-500/15 text-amber-300 border-amber-500/40',
    },
    BALANCED: {
      label: 'Balanced Macro',
      hint: 'No strong macro tilt — stick to A+ stock-specific setups.',
      cls: 'bg-slate-800/80 text-slate-300 border-slate-700',
    },
  };
  const rInfo = regimeMeta[macro.macro_regime_label] || regimeMeta.BALANCED;

  const fmtTriggerPrice = (basePrice: number | null, pct: number) => {
    if (basePrice === null || !Number.isFinite(basePrice)) return '-';
    return (basePrice * (1 + pct / 100)).toFixed(2);
  };

  return (
    <div className="space-y-4">
      {/* ── 1. SIMPLE 3-CARD MORNING BRIEFING ─────────────────────────────────── */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
        {/* Card 1: BofA Macro Posture */}
        <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between gap-2 mb-1.5">
            <span className="text-[11px] font-mono uppercase text-slate-400 flex items-center gap-1.5">
              <Scale className="w-3.5 h-3.5 text-indigo-400" />
              1. Institutional Macro Posture
            </span>
            <span className="text-[10px] font-mono text-slate-500">As of {data.as_of_date}</span>
          </div>
          <div className={`inline-flex w-fit px-2.5 py-1 rounded-lg border text-xs font-bold mb-1.5 ${rInfo.cls}`}>
            {rInfo.label}
          </div>
          <p className="text-xs text-slate-400">{rInfo.hint}</p>
          <div className="mt-2 pt-2 border-t border-slate-800/80 flex items-center justify-between text-[11px] font-mono text-slate-400">
            <span>
              Spot:{' '}
              <strong className={macro.mlb_bist30_spot_net_tl >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                {formatTL(macro.mlb_bist30_spot_net_tl)}
              </strong>
            </span>
            <span>
              F_XU030:{' '}
              <strong className={macro.mlb_xu030_fut_net_tl >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                {formatTL(macro.mlb_xu030_fut_net_tl)}
              </strong>
            </span>
            <span>Hedge: {(macro.mlb_macro_hedge_ratio * 100).toFixed(0)}%</span>
          </div>
        </div>

        {/* Card 2: Overnight F_XU030 Evening Gap */}
        <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between gap-2 mb-1.5">
            <span className="text-[11px] font-mono uppercase text-slate-400 flex items-center gap-1.5">
              <Activity className="w-3.5 h-3.5 text-cyan-400" />
              2. F_XU030 Evening Move (19:00–23:00)
            </span>
          </div>
          <div className="flex items-baseline gap-2 mb-1.5">
            <span
              className={`text-2xl font-mono font-extrabold ${
                (macro.xu030_eve_return_pct ?? 0) >= 0 ? 'text-emerald-400' : 'text-rose-400'
              }`}
            >
              {macro.xu030_eve_return_pct !== null
                ? `${macro.xu030_eve_return_pct >= 0 ? '+' : ''}${macro.xu030_eve_return_pct.toFixed(2)}%`
                : 'N/A'}
            </span>
            <span className="text-xs text-slate-400 font-mono">
              (81.9% open-gap accuracy)
            </span>
          </div>
          <p className="text-xs text-slate-400">
            Opposing evening gaps give stronger fade/rebound entries at the open; avoid chasing agreeing gaps.
          </p>
        </div>

        {/* Card 3: VIOP Basis & Expiry Check */}
        <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between gap-2 mb-1.5">
            <span className="text-[11px] font-mono uppercase text-slate-400 flex items-center gap-1.5">
              <AlertTriangle className="w-3.5 h-3.5 text-amber-400" />
              3. VIOP Funding & Expiry Check
            </span>
            {macro.is_expiry_week ? (
              <span className="text-[10px] font-mono font-bold px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/40">
                VADE SONU ({macro.xu030_days_to_expiry}d)
              </span>
            ) : (
              <span className="text-[10px] font-mono text-emerald-400">
                {macro.xu030_days_to_expiry ?? '-'}d to expiry
              </span>
            )}
          </div>
          <div className="flex items-baseline gap-2 mb-1.5">
            <span className="text-2xl font-mono font-extrabold text-cyan-300">
              {macro.xu030_excess_basis_pct !== null
                ? `${macro.xu030_excess_basis_pct >= 0 ? '+' : ''}${macro.xu030_excess_basis_pct.toFixed(1)}%`
                : 'N/A'}
            </span>
            <span className="text-xs text-slate-400 font-mono">XU030 excess basis vs TCMB</span>
          </div>
          <p className="text-xs text-slate-400">
            All signals below use pure Spot + VIOP microstructure (zero news headlines).
          </p>
        </div>
      </div>

      {/* ── 2. TWO-COLUMN SIMPLE TRADER WORKSPACE ─────────────────────────────── */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        {/* LEFT: SAME-DAY 11:30 TRIGGERS (OUR HIGHEST-ACCURACY ENGINE) */}
        <div className="bg-slate-900/80 border border-cyan-500/30 rounded-2xl p-4 space-y-3 shadow-lg">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-slate-800">
            <div>
              <h2 className="text-sm font-bold text-white flex items-center gap-2">
                <Clock className="w-4 h-4 text-cyan-400" />
                Same-Day 11:30 Triggers (Exit 18:05 Close)
              </h2>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Enter at 11:30 ONLY if price crosses the trigger <strong>and</strong> kept moving same direction since 10:30.
              </p>
            </div>
            <div className="flex items-center gap-2 font-mono text-[11px]">
              <span className="px-2 py-1 rounded-lg bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 font-bold">
                90D Hit: {useAplusTriggers ? audited1130Aplus?.toFixed(1) : audited1130High?.toFixed(1)}%
              </span>
              <button
                onClick={() => setUseAplusTriggers((v) => !v)}
                className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200"
              >
                {useAplusTriggers ? 'Tier: A+ (Strict)' : 'Tier: HIGH (More Trades)'}
              </button>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse font-mono text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[10px] uppercase text-slate-400">
                  <th className="py-2 pr-2">Stock</th>
                  <th className="py-2 px-2 text-right">Last Close</th>
                  <th className="py-2 px-2 text-right">BUY if ≥ (11:30)</th>
                  <th className="py-2 px-2 text-right">SELL if ≤ (11:30)</th>
                  <th className="py-2 pl-2">Open Context</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {tacticalShown.map((item) => {
                  const buyPct = useAplusTriggers ? item.aplus_buy_trigger_1130_pct : item.buy_trigger_1130_pct;
                  const sellPct = useAplusTriggers ? item.aplus_sell_trigger_1130_pct : item.sell_trigger_1130_pct;
                  return (
                    <tr
                      key={item.symbol}
                      onClick={() => onSelectSymbol(item.symbol, 'candles')}
                      className="hover:bg-slate-800/50 cursor-pointer transition-colors"
                    >
                      <td className="py-2 pr-2">
                        <div className="font-bold text-white">{item.symbol}</div>
                        <div className="text-[10px] text-slate-500">
                          Bias: <span className={item.eod_bias === 'BUY' ? 'text-emerald-400' : item.eod_bias === 'SELL' ? 'text-rose-400' : 'text-slate-400'}>{item.eod_bias}</span>
                        </div>
                      </td>
                      <td className="py-2 px-2 text-right text-slate-300">
                        {item.current_price !== null ? `${item.current_price.toFixed(2)}` : '-'}
                      </td>
                      <td className="py-2 px-2 text-right">
                        <div className="text-emerald-400 font-bold">
                          {fmtTriggerPrice(item.current_price, buyPct)} TL
                        </div>
                        <div className="text-[10px] text-slate-500">
                          ({buyPct >= 0 ? '+' : ''}{buyPct.toFixed(2)}%)
                        </div>
                      </td>
                      <td className="py-2 px-2 text-right">
                        <div className="text-rose-400 font-bold">
                          {fmtTriggerPrice(item.current_price, sellPct)} TL
                        </div>
                        <div className="text-[10px] text-slate-500">
                          ({sellPct >= 0 ? '+' : ''}{sellPct.toFixed(2)}%)
                        </div>
                      </td>
                      <td className="py-2 pl-2">
                        {item.eve_gap_tag === 'FADE_REBOUND_ENTRY' ? (
                          <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                            <CheckCircle2 className="w-3 h-3" /> Better Entry
                          </span>
                        ) : item.eve_gap_tag === 'GAP_CHASING_CAUTION' ? (
                          <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] bg-amber-500/15 text-amber-300 border border-amber-500/30">
                            Gap Caution
                          </span>
                        ) : (
                          <span className="text-[10px] text-slate-500">Normal</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="pt-1 flex justify-end">
            <button
              onClick={() => setShowAllTactical((v) => !v)}
              className="flex items-center gap-1 text-[11px] font-mono text-slate-400 hover:text-white"
            >
              {showAllTactical ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
              {showAllTactical ? 'Show Top 10' : `Show All ${tacticalAll.length} BIST 30 Stocks`}
            </button>
          </div>
        </div>

        {/* RIGHT: 10-DAY POOLED SWING SETUPS (TOP 5 A+ / TOP 5 HIGH ONLY) */}
        <div className="bg-slate-900/80 border border-indigo-500/30 rounded-2xl p-4 space-y-3 shadow-lg">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-slate-800">
            <div>
              <h2 className="text-sm font-bold text-white flex items-center gap-2">
                <TrendingUp className="w-4 h-4 text-indigo-400" />
                10-Day Swing Setups (Pooled Spot + VIOP)
              </h2>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Crowned: <strong className="text-indigo-300">{champ10d}</strong> • Top 5 A+ &amp; Top 5 HIGH only (other 20 stocks = WAIT).
              </p>
            </div>
            <div className="flex items-center gap-2 font-mono text-[11px]">
              {audited10dHr !== null && audited10dHr !== undefined && (
                <span className="px-2 py-1 rounded-lg bg-indigo-500/15 border border-indigo-500/30 text-indigo-200 font-bold">
                  90D: {audited10dHr.toFixed(1)}% ({audited10dRet !== null && audited10dRet !== undefined ? `${audited10dRet >= 0 ? '+' : ''}${audited10dRet.toFixed(2)}%` : ''})
                </span>
              )}
              <button
                onClick={() => setShowAuditTrack((v) => !v)}
                className={`flex items-center gap-1 px-2.5 py-1 rounded-lg border ${
                  showAuditTrack
                    ? 'bg-emerald-500/20 text-emerald-200 border-emerald-500/40'
                    : 'bg-slate-800 hover:bg-slate-700 border-slate-700 text-slate-200'
                }`}
              >
                <History className="w-3.5 h-3.5" />
                {showAuditTrack ? 'Live Setups' : '90D Track'}
              </button>
            </div>
          </div>

          {!showAuditTrack ? (
            <>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse font-mono text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-[10px] uppercase text-slate-400">
                      <th className="py-2 pr-2">Stock</th>
                      <th className="py-2 px-2">Tier</th>
                      <th className="py-2 px-2">Action</th>
                      <th className="py-2 px-2 text-right">Last Close</th>
                      <th className="py-2 px-2 text-right">Score</th>
                      <th className="py-2 pl-2">BIG5 Arb Check</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {swing10Shown.map((item) => (
                      <tr
                        key={item.symbol}
                        onClick={() => onSelectSymbol(item.symbol, 'candles')}
                        className="hover:bg-slate-800/50 cursor-pointer transition-colors"
                      >
                        <td className="py-2 pr-2 font-bold text-white">{item.symbol}</td>
                        <td className="py-2 px-2">
                          <span
                            className={`px-2 py-0.5 rounded text-[10px] font-bold border ${
                              item.conviction_tier === 'A+'
                                ? 'bg-amber-500/20 text-amber-300 border-amber-500/40'
                                : item.conviction_tier === 'HIGH'
                                ? 'bg-indigo-500/20 text-indigo-300 border-indigo-500/40'
                                : 'bg-slate-800 text-slate-500 border-slate-700'
                            }`}
                          >
                            {item.conviction_tier}
                          </span>
                        </td>
                        <td className="py-2 px-2">
                          {item.action === 'BUY' ? (
                            <span className="inline-flex items-center gap-1 text-emerald-400 font-bold">
                              <TrendingUp className="w-3.5 h-3.5" /> BUY
                            </span>
                          ) : item.action === 'SELL' ? (
                            <span className="inline-flex items-center gap-1 text-rose-400 font-bold">
                              <TrendingDown className="w-3.5 h-3.5" /> SELL
                            </span>
                          ) : (
                            <span className="text-slate-500">WAIT</span>
                          )}
                        </td>
                        <td className="py-2 px-2 text-right text-slate-300">
                          {item.current_price !== null ? `${item.current_price.toFixed(2)}` : '-'}
                        </td>
                        <td
                          className={`py-2 px-2 text-right font-bold ${
                            item.pred_return_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'
                          }`}
                        >
                          {item.pred_return_pct >= 0 ? '+' : ''}
                          {item.pred_return_pct.toFixed(2)}%
                        </td>
                        <td className="py-2 pl-2">
                          {item.is_carry_arb_dominated ? (
                            <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] bg-amber-500/15 text-amber-300 border border-amber-500/30">
                              <ShieldAlert className="w-3 h-3" />
                              Carry Arb ({(item.big5_hedge_ratio * 100).toFixed(0)}%)
                            </span>
                          ) : (
                            <span className="text-[10px] text-slate-400">Directional</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="pt-1 flex justify-end">
                <button
                  onClick={() => setShowAllSwing((v) => !v)}
                  className="flex items-center gap-1 text-[11px] font-mono text-slate-400 hover:text-white"
                >
                  {showAllSwing ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                  {showAllSwing ? 'Show Actionable Only (Top 10)' : `Show All ${swing10All.length} BIST 30 Stocks`}
                </button>
              </div>
            </>
          ) : (
            <div className="overflow-x-auto max-h-96 overflow-y-auto">
              <table className="w-full text-left border-collapse font-mono text-xs">
                <thead className="sticky top-0 bg-slate-900">
                  <tr className="border-b border-slate-800 text-[10px] uppercase text-slate-400">
                    <th className="py-2 pr-2">Dates</th>
                    <th className="py-2 px-2">Stock</th>
                    <th className="py-2 px-2">Call</th>
                    <th className="py-2 px-2 text-right">Trade PnL</th>
                    <th className="py-2 pl-2 text-right">Result</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {backtest10.map((b) => (
                    <tr
                      key={`${b.trade_date}-${b.symbol}`}
                      onClick={() => onSelectSymbol(b.symbol, 'candles')}
                      className="hover:bg-slate-800/50 cursor-pointer"
                    >
                      <td className="py-1.5 pr-2 text-slate-400">
                        {b.trade_date} → {b.target_date_end}
                      </td>
                      <td className="py-1.5 px-2 font-bold text-white">{b.symbol}</td>
                      <td className={`py-1.5 px-2 font-bold ${b.action === 'BUY' ? 'text-emerald-400' : 'text-rose-400'}`}>
                        {b.action} ({b.conviction_tier})
                      </td>
                      <td
                        className={`py-1.5 px-2 text-right font-bold ${
                          b.directional_return_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'
                        }`}
                      >
                        {b.directional_return_pct >= 0 ? '+' : ''}
                        {b.directional_return_pct.toFixed(2)}%
                      </td>
                      <td className="py-1.5 pl-2 text-right">
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                            b.is_hit ? 'bg-emerald-500/20 text-emerald-300' : 'bg-rose-500/20 text-rose-300'
                          }`}
                        >
                          {b.is_hit ? 'HIT' : 'MISS'}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
