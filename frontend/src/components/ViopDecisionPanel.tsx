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
  ShieldAlert,
  TrendingUp,
  TrendingDown,
  Activity,
  Clock,
  Scale,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';

interface ViopDecisionPanelProps {
  onSelectSymbol: (symbol: string) => void;
  currentTradeDate?: string;
}

type EngineTab = 'swing_10d' | 'swing_5d' | 'tactical_1130';

export const ViopDecisionPanel: React.FC<ViopDecisionPanelProps> = ({
  onSelectSymbol,
  currentTradeDate,
}) => {
  const [activeTab, setActiveTab] = useState<EngineTab>('swing_10d');
  const [showWaitRows, setShowWaitRows] = useState<boolean>(false);
  const [showAuditLedger, setShowAuditLedger] = useState<boolean>(false);

  const { data, isLoading } = useQuery({
    queryKey: ['viop-decision-radar', currentTradeDate],
    queryFn: () => fetchViopDecisionRadar(currentTradeDate),
    staleTime: 60 * 1000,
    refetchOnWindowFocus: false,
  });

  if (isLoading || !data || data.status !== 'ok' || !data.macro) {
    return null;
  }

  const macro = data.macro;
  const swingList: ViopSwingItem[] = activeTab === 'swing_10d' ? data.swing_10d : data.swing_5d;
  const swingBacktest: ViopSwingBacktestItem[] =
    activeTab === 'swing_10d' ? data.swing_10d_backtest || [] : data.swing_5d_backtest || [];
  const activeChampion = swingList[0]?.champion_model || 'Ridge';
  const actionableSwings = swingList.filter((s) => s.conviction_tier !== 'WAIT');
  const displayedSwings = showWaitRows ? swingList : actionableSwings;
  const tacticalList: ViopTacticalItem[] = showWaitRows
    ? data.tactical_1130
    : data.tactical_1130.slice(0, 10);

  const regimeColors: Record<string, string> = {
    UNHEDGED_RISK_ON: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40',
    UNHEDGED_RISK_OFF: 'bg-rose-500/20 text-rose-300 border-rose-500/40',
    HEDGED_ARB: 'bg-amber-500/20 text-amber-300 border-amber-500/40',
    BALANCED: 'bg-slate-700/60 text-slate-300 border-slate-600/50',
  };

  const regimeLabels: Record<string, string> = {
    UNHEDGED_RISK_ON: 'MLB Unhedged Risk-On',
    UNHEDGED_RISK_OFF: 'MLB Unhedged Risk-Off',
    HEDGED_ARB: 'MLB Hedged Index Arb',
    BALANCED: 'MLB Balanced Macro',
  };

  const auditedSwingHr = actionableSwings[0]?.audited_90d_hit_rate_pct;
  const auditedSwingRet = actionableSwings[0]?.audited_90d_avg_ret_pct;
  const auditedTactAplus = data.tactical_1130[0]?.audited_90d_aplus_hit_pct;

  return (
    <div className="bg-slate-900/80 border border-indigo-500/30 rounded-2xl p-4 shadow-lg backdrop-blur-md space-y-4">
      {/* ── TOP BANNER: BofA MACRO HEDGE + F_XU030 EVENING GAP + EXPIRY ── */}
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-800/80">
        <div className="flex items-center gap-2.5">
          <div className="p-2 rounded-xl bg-indigo-500/15 border border-indigo-500/30 text-indigo-300">
            <Scale className="w-4 h-4" />
          </div>
          <div>
            <div className="flex items-center gap-2 flex-wrap">
              <h2 className="text-sm font-bold text-white tracking-wide">
                VIOP High-Conviction Decision Radar
              </h2>
              <span
                className={`text-[10px] font-mono font-bold uppercase px-2 py-0.5 rounded-full border ${
                  regimeColors[macro.macro_regime_label] || regimeColors.BALANCED
                }`}
              >
                {regimeLabels[macro.macro_regime_label] || macro.macro_regime_label}
              </span>
              {macro.is_expiry_week && (
                <span className="text-[10px] font-mono font-bold uppercase px-2 py-0.5 rounded-full bg-amber-500/20 text-amber-300 border border-amber-500/40 flex items-center gap-1">
                  <AlertTriangle className="w-3 h-3" />
                  Vade Sonu ({macro.xu030_days_to_expiry}d)
                </span>
              )}
            </div>
            <p className="text-[11px] text-slate-400">
              Pure Spot + VIOP Microstructure (Zero News) • High-Conviction Gating • As of {data.as_of_date}
            </p>
          </div>
        </div>

        {/* Macro KPI Pills */}
        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
          <div className="px-2.5 py-1.5 rounded-lg bg-slate-950/70 border border-slate-800">
            <span className="text-slate-400">MLB Spot / F_XU030: </span>
            <span className={macro.mlb_bist30_spot_net_tl >= 0 ? 'text-emerald-400 font-bold' : 'text-rose-400 font-bold'}>
              {formatTL(macro.mlb_bist30_spot_net_tl)}
            </span>
            <span className="text-slate-500"> / </span>
            <span className={macro.mlb_xu030_fut_net_tl >= 0 ? 'text-emerald-400 font-bold' : 'text-rose-400 font-bold'}>
              {formatTL(macro.mlb_xu030_fut_net_tl)}
            </span>
            <span className="text-slate-500 ml-1.5">
              (Hedge {(macro.mlb_macro_hedge_ratio * 100).toFixed(0)}%)
            </span>
          </div>

          <div className="px-2.5 py-1.5 rounded-lg bg-slate-950/70 border border-slate-800">
            <span className="text-slate-400">F_XU030 Eve (19–23h): </span>
            {macro.xu030_eve_return_pct !== null ? (
              <span
                className={
                  macro.xu030_eve_return_pct >= 0
                    ? 'text-emerald-400 font-bold'
                    : 'text-rose-400 font-bold'
                }
              >
                {macro.xu030_eve_return_pct >= 0 ? '+' : ''}
                {macro.xu030_eve_return_pct.toFixed(2)}%
              </span>
            ) : (
              <span className="text-slate-500">N/A</span>
            )}
          </div>

          <div className="px-2.5 py-1.5 rounded-lg bg-slate-950/70 border border-slate-800">
            <span className="text-slate-400">XU030 Excess Basis: </span>
            <span
              className={
                (macro.xu030_excess_basis_pct ?? 0) >= 0
                  ? 'text-amber-300 font-bold'
                  : 'text-cyan-300 font-bold'
              }
            >
              {macro.xu030_excess_basis_pct !== null
                ? `${macro.xu030_excess_basis_pct >= 0 ? '+' : ''}${macro.xu030_excess_basis_pct.toFixed(1)}%`
                : 'N/A'}
            </span>
            <span className="text-slate-500 ml-1">({macro.xu030_days_to_expiry ?? '-'}d DTE)</span>
          </div>
        </div>
      </div>

      {/* ── ENGINE TABS ── */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 bg-slate-950/80 p-1 rounded-xl border border-slate-800">
          <button
            onClick={() => setActiveTab('swing_10d')}
            className={`px-3 py-1 rounded-lg text-xs font-mono font-bold transition-all ${
              activeTab === 'swing_10d'
                ? 'bg-indigo-500/25 text-indigo-200 border border-indigo-500/50'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            10D Pooled Swing ({data.swing_10d.filter((x) => x.conviction_tier !== 'WAIT').length} Actionable)
          </button>
          <button
            onClick={() => setActiveTab('swing_5d')}
            className={`px-3 py-1 rounded-lg text-xs font-mono font-bold transition-all ${
              activeTab === 'swing_5d'
                ? 'bg-indigo-500/25 text-indigo-200 border border-indigo-500/50'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            5D Pooled Swing ({data.swing_5d.filter((x) => x.conviction_tier !== 'WAIT').length} Actionable)
          </button>
          <button
            onClick={() => setActiveTab('tactical_1130')}
            className={`px-3 py-1 rounded-lg text-xs font-mono font-bold transition-all flex items-center gap-1.5 ${
              activeTab === 'tactical_1130'
                ? 'bg-cyan-500/25 text-cyan-200 border border-cyan-500/50'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Clock className="w-3.5 h-3.5" />
            11:30 Tactical + Evening Gap
          </button>
        </div>

        <div className="flex items-center gap-3 text-[11px] font-mono flex-wrap">
          {activeTab !== 'tactical_1130' && (
            <span className="px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">
              Crowned: <strong>{activeChampion}</strong>
            </span>
          )}
          {activeTab !== 'tactical_1130' && auditedSwingHr !== null && auditedSwingHr !== undefined && (
            <span className="text-slate-400">
              Audited 90D A+ Hit:{' '}
              <strong className="text-emerald-400">{auditedSwingHr.toFixed(1)}%</strong>
              {auditedSwingRet !== null && auditedSwingRet !== undefined && (
                <span className="text-slate-400">
                  {' '}
                  (Avg <strong className="text-cyan-300">{auditedSwingRet >= 0 ? '+' : ''}{auditedSwingRet.toFixed(2)}%</strong>)
                </span>
              )}
            </span>
          )}
          {activeTab === 'tactical_1130' && auditedTactAplus !== null && auditedTactAplus !== undefined && (
            <span className="text-slate-400">
              Audited 90D A+ (10:30→11:30 Cont.):{' '}
              <strong className="text-emerald-400">{auditedTactAplus.toFixed(1)}%</strong>
            </span>
          )}
          {activeTab !== 'tactical_1130' && swingBacktest.length > 0 && (
            <button
              onClick={() => setShowAuditLedger((v) => !v)}
              className={`px-2.5 py-1 rounded-lg border transition-colors ${
                showAuditLedger
                  ? 'bg-emerald-500/20 text-emerald-200 border-emerald-500/40'
                  : 'bg-slate-800/80 hover:bg-slate-700/80 border-slate-700 text-slate-300'
              }`}
            >
              {showAuditLedger ? 'Live Calls' : '90D Audited Track'}
            </button>
          )}
          {!showAuditLedger && (
            <button
              onClick={() => setShowWaitRows((v) => !v)}
              className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-800/80 hover:bg-slate-700/80 border border-slate-700 text-slate-300"
            >
              {showWaitRows ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
              {showWaitRows ? 'Actionable Only' : 'Show All 30'}
            </button>
          )}
        </div>
      </div>

      {/* ── CONTENT TABLE ── */}
      {activeTab !== 'tactical_1130' && showAuditLedger ? (
        <div className="overflow-x-auto max-h-72 overflow-y-auto">
          <table className="w-full text-left border-collapse font-mono text-xs">
            <thead className="sticky top-0 bg-slate-900">
              <tr className="border-b border-slate-800 text-[10px] uppercase text-slate-400">
                <th className="py-2 pr-2">Origin → Exit</th>
                <th className="py-2 px-2">Symbol</th>
                <th className="py-2 px-2">Model</th>
                <th className="py-2 px-2">Tier</th>
                <th className="py-2 px-2">Call</th>
                <th className="py-2 px-2 text-right">Actual %</th>
                <th className="py-2 px-2 text-right">Trade PnL %</th>
                <th className="py-2 pl-2 text-right">Result</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {swingBacktest.map((b) => (
                <tr
                  key={`${b.horizon}-${b.trade_date}-${b.symbol}`}
                  onClick={() => onSelectSymbol(b.symbol)}
                  className="hover:bg-slate-800/50 cursor-pointer"
                >
                  <td className="py-1.5 pr-2 text-slate-400">
                    {b.trade_date} → {b.target_date_end}
                  </td>
                  <td className="py-1.5 px-2 font-bold text-white">{b.symbol}</td>
                  <td className="py-1.5 px-2 text-indigo-300">{b.champion_model}</td>
                  <td className="py-1.5 px-2">
                    <span
                      className={`px-1.5 py-0.5 rounded text-[10px] font-bold border ${
                        b.conviction_tier === 'A+'
                          ? 'bg-amber-500/20 text-amber-300 border-amber-500/40'
                          : 'bg-indigo-500/20 text-indigo-300 border-indigo-500/40'
                      }`}
                    >
                      {b.conviction_tier}
                    </span>
                  </td>
                  <td className={`py-1.5 px-2 font-bold ${b.action === 'BUY' ? 'text-emerald-400' : 'text-rose-400'}`}>
                    {b.action}
                  </td>
                  <td className="py-1.5 px-2 text-right text-slate-300">
                    {b.actual_return_pct >= 0 ? '+' : ''}
                    {b.actual_return_pct.toFixed(2)}%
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
                        b.is_hit
                          ? 'bg-emerald-500/20 text-emerald-300'
                          : 'bg-rose-500/20 text-rose-300'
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
      ) : activeTab !== 'tactical_1130' ? (
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse font-mono text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-[10px] uppercase text-slate-400">
                <th className="py-2 pr-3">Symbol</th>
                <th className="py-2 px-2">Tier</th>
                <th className="py-2 px-2">Action</th>
                <th className="py-2 px-2 text-right">Score %</th>
                <th className="py-2 px-2 text-right">BIG5 Unhedged</th>
                <th className="py-2 px-2">Arb vs Dir</th>
                <th className="py-2 pl-2 text-right">Excess Basis</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {displayedSwings.map((item) => (
                <tr
                  key={`${item.horizon}-${item.symbol}`}
                  onClick={() => onSelectSymbol(item.symbol)}
                  className="hover:bg-slate-800/50 cursor-pointer transition-colors"
                >
                  <td className="py-2 pr-3 font-bold text-white">{item.symbol}</td>
                  <td className="py-2 px-2">
                    <span
                      className={`px-2 py-0.5 rounded text-[10px] font-bold border ${
                        item.conviction_tier === 'A+'
                          ? 'bg-amber-500/20 text-amber-300 border-amber-500/40'
                          : item.conviction_tier === 'HIGH'
                          ? 'bg-indigo-500/20 text-indigo-300 border-indigo-500/40'
                          : 'bg-slate-800 text-slate-400 border-slate-700'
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
                  <td
                    className={`py-2 px-2 text-right font-bold ${
                      item.pred_return_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'
                    }`}
                  >
                    {item.pred_return_pct >= 0 ? '+' : ''}
                    {item.pred_return_pct.toFixed(2)}%
                  </td>
                  <td
                    className={`py-2 px-2 text-right ${
                      item.big5_unhedged_flow_tl >= 0 ? 'text-emerald-300' : 'text-rose-300'
                    }`}
                  >
                    {formatTL(item.big5_unhedged_flow_tl)}
                  </td>
                  <td className="py-2 px-2">
                    {item.is_carry_arb_dominated ? (
                      <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] bg-amber-500/15 text-amber-300 border border-amber-500/30">
                        <ShieldAlert className="w-3 h-3" />
                        Carry Arb ({(item.big5_hedge_ratio * 100).toFixed(0)}%)
                      </span>
                    ) : (
                      <span className="text-[10px] text-slate-400">Directional</span>
                    )}
                  </td>
                  <td className="py-2 pl-2 text-right text-slate-300">
                    {item.excess_basis_pct !== null
                      ? `${item.excess_basis_pct >= 0 ? '+' : ''}${item.excess_basis_pct.toFixed(1)}%`
                      : '-'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse font-mono text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-[10px] uppercase text-slate-400">
                <th className="py-2 pr-3">Symbol</th>
                <th className="py-2 px-2">EOD Bias</th>
                <th className="py-2 px-2 text-right">11:30 BUY ≥</th>
                <th className="py-2 px-2 text-right">11:30 SELL ≤</th>
                <th className="py-2 px-2">Pre-Market Eve Gap</th>
                <th className="py-2 pl-2">BIG5 Spot vs SSF</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {tacticalList.map((item) => (
                <tr
                  key={item.symbol}
                  onClick={() => onSelectSymbol(item.symbol)}
                  className="hover:bg-slate-800/50 cursor-pointer transition-colors"
                >
                  <td className="py-2 pr-3 font-bold text-white">{item.symbol}</td>
                  <td className="py-2 px-2">
                    <span
                      className={`font-bold ${
                        item.eod_bias === 'BUY'
                          ? 'text-emerald-400'
                          : item.eod_bias === 'SELL'
                          ? 'text-rose-400'
                          : 'text-slate-400'
                      }`}
                    >
                      {item.eod_bias} ({item.base_eod_score >= 0 ? '+' : ''}
                      {item.base_eod_score.toFixed(2)}σ)
                    </span>
                  </td>
                  <td className="py-2 px-2 text-right text-emerald-300">
                    {item.buy_trigger_1130_pct >= 0 ? '+' : ''}
                    {item.buy_trigger_1130_pct.toFixed(2)}%
                    <span className="text-[10px] text-slate-500 ml-1">
                      (A+ {item.aplus_buy_trigger_1130_pct >= 0 ? '+' : ''}
                      {item.aplus_buy_trigger_1130_pct.toFixed(1)}%)
                    </span>
                  </td>
                  <td className="py-2 px-2 text-right text-rose-300">
                    {item.sell_trigger_1130_pct >= 0 ? '+' : ''}
                    {item.sell_trigger_1130_pct.toFixed(2)}%
                    <span className="text-[10px] text-slate-500 ml-1">
                      (A+ {item.aplus_sell_trigger_1130_pct >= 0 ? '+' : ''}
                      {item.aplus_sell_trigger_1130_pct.toFixed(1)}%)
                    </span>
                  </td>
                  <td className="py-2 px-2">
                    {item.eve_gap_tag === 'FADE_REBOUND_ENTRY' ? (
                      <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                        <Activity className="w-3 h-3" /> Fade/Rebound Entry
                      </span>
                    ) : item.eve_gap_tag === 'GAP_CHASING_CAUTION' ? (
                      <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] bg-amber-500/15 text-amber-300 border border-amber-500/30">
                        Gap-Chasing Caution
                      </span>
                    ) : (
                      <span className="text-[10px] text-slate-500">Neutral</span>
                    )}
                  </td>
                  <td className="py-2 pl-2">
                    {item.is_carry_arb_dominated ? (
                      <span className="text-[10px] text-amber-300">
                        Carry Arb ({(item.big5_hedge_ratio * 100).toFixed(0)}%)
                      </span>
                    ) : (
                      <span className="text-[10px] text-slate-400">
                        Unhedged {formatTL(item.big5_unhedged_flow_tl)}
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
