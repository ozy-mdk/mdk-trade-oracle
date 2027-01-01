import React, { useState, useEffect } from 'react';
import { useQuery } from '@tanstack/react-query';
import { fetchInstruments, fetchBrokers, fetchDateRange } from './api/client';
import { CandleDashboard } from './components/CandleDashboard';
import { TertipDashboard } from './components/TertipDashboard';
import { OpportunityActionsDashboard } from './components/OpportunityActionsDashboard';
import { MultiHorizonDashboard } from './components/MultiHorizonDashboard';
import { YtdPnlDashboard } from './components/YtdPnlDashboard';
import { IntradaySessionDashboard } from './components/IntradaySessionDashboard';
import { TraderPlaybookDashboard } from './components/TraderPlaybookDashboard';
import {
  LineChart,
  Boxes,
  Clock,
  Sparkles,
  ChevronDown,
  Cpu,
  Database,
  Compass,
  Layers,
  Coins,
  Target,
} from 'lucide-react';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<'plan' | 'candles' | 'tertip' | 'opportunities' | 'multihorizon' | 'ytd_pnl' | 'intraday'>('plan');
  const [selectedSymbol, setSelectedSymbol] = useState<string>('THYAO');
  const [selectedBroker, setSelectedBroker] = useState<string>('MLB');
  const [selectedDate, setSelectedDate] = useState<string>('2026-09-29');
  const [activeHorizon, setActiveHorizon] = useState<string>('1d');
  const [userSelectedManually, setUserSelectedManually] = useState<boolean>(false);
  const [currentTimeTRT, setCurrentTimeTRT] = useState<string>('');

  // Fetch Instruments and Brokers metadata
  const { data: instruments } = useQuery({
    queryKey: ['metaInstruments'],
    queryFn: fetchInstruments,
  });

  const { data: brokers } = useQuery({
    queryKey: ['metaBrokers'],
    queryFn: fetchBrokers,
  });

  // Fetch dynamic available date range from lakehouse
  const { data: dateRange } = useQuery({
    queryKey: ['metaDateRange'],
    queryFn: () => fetchDateRange(),
  });

  useEffect(() => {
    if (dateRange?.latest_date && !userSelectedManually) {
      setSelectedDate(dateRange.latest_date);
    }
  }, [dateRange?.latest_date, userSelectedManually]);

  // Live TRT Clock (Turkish Time / Europe/Istanbul / UTC+3)
  useEffect(() => {
    const updateTime = () => {
      const now = new Date();
      const trtStr = now.toLocaleTimeString('tr-TR', {
        timeZone: 'Europe/Istanbul',
        hour12: false,
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      });
      setCurrentTimeTRT(trtStr);
    };
    updateTime();
    const interval = setInterval(updateTime, 1000);
    return () => clearInterval(interval);
  }, []);

  const handleSelectSymbol = (sym: string, tab?: 'candles' | 'tertip' | 'opportunities' | 'multihorizon') => {
    setSelectedSymbol(sym);
    if (tab) {
      setActiveTab(tab);
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#070b14] text-slate-100 font-sans">
      {/* Top Institutional Workstation Header */}
      <header className="sticky top-0 z-50 glass-panel border-b border-slate-800/80 px-4 py-2.5 shadow-xl">
        <div className="max-w-[1920px] mx-auto flex flex-wrap items-center justify-between gap-3">
          {/* Brand & Mission Badge */}
          <div className="flex items-center space-x-3">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-cyan-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-cyan-500/20">
              <Sparkles className="w-4 h-4 text-white" />
            </div>
            <div>
              <div className="flex items-center space-x-2">
                <span className="font-extrabold text-sm tracking-wider text-white">
                  MDK TRADING ORACLE
                </span>
                <span className="text-[10px] font-mono font-semibold px-1.5 py-0.2 rounded bg-cyan-500/10 text-cyan-400 border border-cyan-500/30">
                  WORKSTATION
                </span>
              </div>
              <div className="text-[10px] text-slate-400 hidden sm:block">
                Institutional Order Flow & Algorithmic Footprints Tracker
              </div>
            </div>
          </div>

          {/* Central Controls: Symbol, Broker, Date */}
          <div className="flex flex-wrap items-center gap-2">
            {/* Symbol Selector */}
            <div className="relative">
              <select
                value={selectedSymbol}
                onChange={(e) => setSelectedSymbol(e.target.value)}
                aria-label="Stock Symbol"
                className={`bg-slate-900 border ${
                  selectedSymbol === 'XU030'
                    ? 'border-cyan-500/80 text-cyan-300 shadow-sm shadow-cyan-500/20'
                    : 'border-slate-700/80 text-white'
                } hover:border-cyan-500/50 rounded-lg px-3 py-1.5 text-xs font-mono font-bold focus:outline-none appearance-none pr-8 cursor-pointer transition-colors shadow-inner`}
              >
                <optgroup label="Index Benchmark / Total Basket" className="bg-slate-900 text-cyan-400 font-semibold">
                  {(instruments || [])
                    .filter((inst) => inst.symbol === 'XU030')
                    .map((inst) => (
                      <option key={inst.symbol} value={inst.symbol} className="bg-slate-900 text-cyan-300 font-bold">
                        {inst.symbol} — BIST 30 (Total Basket Sum)
                      </option>
                    ))}
                </optgroup>
                <optgroup label="BIST 30 Constituent Equities" className="bg-slate-900 text-slate-400 font-semibold">
                  {(instruments || [])
                    .filter((inst) => inst.symbol !== 'XU030' && (inst.index_name === 'BIST30' || inst.index_name === 'BENCHMARK'))
                    .map((inst) => (
                      <option key={inst.symbol} value={inst.symbol} className="bg-slate-900 text-slate-100 font-medium">
                        {inst.symbol} — {inst.name.length > 24 ? inst.name.substring(0, 24) + '...' : inst.name}
                      </option>
                    ))}
                </optgroup>
                <optgroup label="Other Tracked Equities" className="bg-slate-900 text-slate-400 font-semibold">
                  {(instruments || [])
                    .filter((inst) => inst.symbol !== 'XU030' && inst.index_name !== 'BIST30' && inst.index_name !== 'BENCHMARK')
                    .map((inst) => (
                      <option key={inst.symbol} value={inst.symbol} className="bg-slate-900 text-slate-300">
                        {inst.symbol} — {inst.name.length > 24 ? inst.name.substring(0, 24) + '...' : inst.name}
                      </option>
                    ))}
                </optgroup>
              </select>
              <ChevronDown className="w-3.5 h-3.5 text-slate-400 absolute right-2.5 top-1/2 transform -translate-y-1/2 pointer-events-none" />
            </div>

            {/* Broker Selector */}
            <div className="relative">
              <select
                value={selectedBroker}
                onChange={(e) => setSelectedBroker(e.target.value)}
                aria-label="Broker Institution"
                className={`bg-slate-900 border ${
                  selectedBroker === 'BIG5'
                    ? 'border-indigo-500/80 text-cyan-300 shadow-sm shadow-indigo-500/20'
                    : selectedBroker === 'KAMU'
                    ? 'border-emerald-500/80 text-emerald-300 shadow-sm shadow-emerald-500/20'
                    : 'border-slate-700/80 text-slate-200'
                } hover:border-cyan-500/50 rounded-lg px-3 py-1.5 text-xs font-mono font-semibold focus:outline-none appearance-none pr-8 cursor-pointer transition-colors shadow-inner`}
              >
                <optgroup label="Primary Institutional Target" className="bg-slate-900 text-slate-400 font-semibold">
                  {(brokers || [])
                    .filter((b) => b.broker_id === 'MLB')
                    .map((b) => (
                      <option key={b.broker_id} value={b.broker_id} className="bg-slate-900 text-slate-100 font-bold">
                        {b.broker_id} — {b.broker_name}
                      </option>
                    ))}
                </optgroup>
                <optgroup label="Institutional Bundles" className="bg-slate-900 text-slate-400 font-semibold">
                  {(brokers || [])
                    .filter((b) => b.broker_id === 'BIG5')
                    .map((b) => (
                      <option key={b.broker_id} value={b.broker_id} className="bg-slate-900 text-cyan-300 font-bold">
                        BIG FIVE — (Bundle: YKR, IYM, AKM, GRM)
                      </option>
                    ))}
                  {(brokers || [])
                    .filter((b) => b.broker_id === 'KAMU')
                    .map((b) => (
                      <option key={b.broker_id} value={b.broker_id} className="bg-slate-900 text-emerald-300 font-bold">
                        KAMU — (State: ZRY, VKY, HLY, TRA)
                      </option>
                    ))}
                </optgroup>
                <optgroup label="State Desks (Individual)" className="bg-slate-900 text-slate-400 font-semibold">
                  {(brokers || [])
                    .filter((b) => ['ZRY', 'VKY', 'HLY', 'TRA'].includes(b.broker_id))
                    .map((b) => (
                      <option key={b.broker_id} value={b.broker_id} className="bg-slate-900 text-slate-100 font-medium">
                        {b.broker_id} — {b.broker_name}
                      </option>
                    ))}
                </optgroup>
                <optgroup label="Big Five Participants (Individual)" className="bg-slate-900 text-slate-400 font-semibold">
                  {(brokers || [])
                    .filter((b) => ['YKR', 'IYM', 'AKM', 'GRM'].includes(b.broker_id))
                    .map((b) => (
                      <option key={b.broker_id} value={b.broker_id} className="bg-slate-900 text-slate-100 font-medium">
                        {b.broker_id} — {b.broker_name}
                      </option>
                    ))}
                </optgroup>
                <optgroup label="Other Market Brokers" className="bg-slate-900 text-slate-400 font-semibold">
                  {(brokers || [])
                    .filter((b) => !['MLB', 'BIG5', 'KAMU', 'YKR', 'IYM', 'AKM', 'GRM', 'ZRY', 'VKY', 'HLY'].includes(b.broker_id))
                    .map((b) => (
                      <option key={b.broker_id} value={b.broker_id} className="bg-slate-900 text-slate-300">
                        {b.broker_id} — {b.broker_name}
                      </option>
                    ))}
                </optgroup>
              </select>
              <ChevronDown className="w-3.5 h-3.5 text-slate-400 absolute right-2.5 top-1/2 transform -translate-y-1/2 pointer-events-none" />
            </div>

            {/* Date Selector */}
            <div className="flex items-center space-x-1.5 bg-slate-900 border border-slate-800 rounded-lg px-2.5 py-1 text-xs">
              <span className="text-slate-400 text-[11px]">Session:</span>
              <input
                type="date"
                value={selectedDate}
                min={dateRange?.min_date}
                max={dateRange?.max_date}
                onChange={(e) => {
                  setSelectedDate(e.target.value);
                  setUserSelectedManually(true);
                }}
                aria-label="Trading Session Date"
                className="bg-transparent text-slate-200 text-xs font-mono focus:outline-none cursor-pointer"
              />
              {dateRange && selectedDate !== dateRange.latest_date ? (
                <button
                  onClick={() => {
                    setSelectedDate(dateRange.latest_date);
                    setUserSelectedManually(false);
                  }}
                  className="ml-1 px-1.5 py-0.5 text-[10px] font-mono font-bold bg-cyan-500/20 text-cyan-300 hover:bg-cyan-500/30 rounded border border-cyan-500/40 transition-colors"
                  title={`Jump to latest session (${dateRange.latest_date})`}
                >
                  Latest
                </button>
              ) : (
                <span className="ml-1 px-1 py-0.2 text-[9px] font-mono font-bold bg-emerald-500/10 text-emerald-400 rounded border border-emerald-500/30">
                  LATEST
                </span>
              )}
            </div>
          </div>

          {/* Engine Status & Live TRT Clock */}
          <div className="flex items-center space-x-3 text-xs">
            <div className="hidden lg:flex items-center space-x-2 text-[11px] text-slate-400 bg-slate-900/60 px-2.5 py-1 rounded-md border border-slate-800">
              <Database className="w-3 h-3 text-emerald-400" />
              <span>TimescaleDB</span>
              <span className="text-slate-600">•</span>
              <Cpu className="w-3 h-3 text-cyan-400" />
              <span>M5 Mac Pro</span>
            </div>

            <div className="flex items-center space-x-1.5 bg-cyan-950/40 border border-cyan-500/30 px-3 py-1 rounded-lg text-cyan-300 font-mono font-semibold">
              <Clock className="w-3.5 h-3.5 text-cyan-400" />
              <span>{currentTimeTRT || '09:55:00'} TRT</span>
            </div>
          </div>
        </div>

        {/* Modular Workstation Navigation Tabs */}
        <div className="max-w-[1920px] mx-auto mt-2.5 flex items-center space-x-1 border-t border-slate-800/60 pt-2 overflow-x-auto">
          {[
            { id: 'plan', label: 'Daily Trading Plan (VIOP)', icon: Target },
            { id: 'candles', label: 'Candlestick & Order Flow', icon: LineChart },
            { id: 'tertip', label: 'FIFO Tertip Inventory', icon: Boxes },
            { id: 'intraday', label: 'Intraday Session (Legacy)', icon: Clock },
            { id: 'multihorizon', label: 'Multi-Horizon Hub', icon: Layers },
            { id: 'opportunities', label: 'Opportunity Radar (Legacy)', icon: Compass },
            { id: 'ytd_pnl', label: 'Institutional YTD P&L', icon: Coins },
          ].map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id as any)}
                className={`flex items-center space-x-2 px-3.5 py-1.5 rounded-lg text-xs font-semibold whitespace-nowrap transition-all ${
                  isActive
                    ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40 shadow-sm shadow-amber-500/10'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/40'
                }`}
              >
                <Icon className={`w-3.5 h-3.5 ${isActive ? 'text-amber-400' : 'text-slate-400'}`} />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>
      </header>

      {/* Main Workstation Workspace Area */}
      <main className="flex-1 max-w-[1920px] w-full mx-auto p-4">
        {activeTab === 'plan' && (
          <TraderPlaybookDashboard
            onSelectSymbol={handleSelectSymbol}
            currentTradeDate={selectedDate}
          />
        )}

        {activeTab === 'candles' && (
          <CandleDashboard
            symbol={selectedSymbol}
            brokerId={selectedBroker}
            tradeDate={selectedDate}
          />
        )}

        {activeTab === 'tertip' && (
          <TertipDashboard
            brokerId={selectedBroker}
            symbol={selectedSymbol}
            tradeDate={selectedDate}
            onSelectSymbol={handleSelectSymbol}
          />
        )}


        {activeTab === 'opportunities' && (
          <OpportunityActionsDashboard
            onSelectSymbol={handleSelectSymbol}
            onNavigateTab={(tab) => setActiveTab(tab)}
            currentTradeDate={selectedDate}
            activeHorizon={activeHorizon}
            onHorizonChange={setActiveHorizon}
          />
        )}


        {activeTab === 'intraday' && <IntradaySessionDashboard symbol={selectedSymbol} />}

        {activeTab === 'multihorizon' && (
          <MultiHorizonDashboard
            symbol={selectedSymbol}
            tradeDate={selectedDate}
            activeHorizon={activeHorizon}
            onHorizonChange={setActiveHorizon}
            onSelectSymbol={handleSelectSymbol}
            onNavigateTab={(tab) => setActiveTab(tab as any)}
          />
        )}

        {activeTab === 'ytd_pnl' && (
          <YtdPnlDashboard
            symbol={selectedSymbol}
            tradeDate={selectedDate}
            onSelectSymbol={handleSelectSymbol}
          />
        )}
      </main>

      {/* Micro-Footer Status Ribbon */}
      <footer className="glass-panel border-t border-slate-800/80 px-4 py-2 text-[11px] text-slate-500 flex flex-wrap items-center justify-between">
        <div>
          MDK Trading Oracle • Zero-Lookahead Institutional Order Flow Analytics • PostgreSQL 16 + TimescaleDB + React 18
        </div>
        <div className="font-mono text-slate-400">
          Selected: <span className="text-white font-semibold">{selectedSymbol === 'XU030' ? 'XU030 (BIST 30 Basket Total)' : selectedSymbol}</span> | Broker: <span className={`font-semibold ${selectedBroker === 'BIG5' ? 'text-cyan-300' : selectedBroker === 'KAMU' ? 'text-emerald-300' : 'text-white'}`}>{selectedBroker === 'BIG5' ? 'BIG FIVE (Bundle)' : selectedBroker === 'KAMU' ? 'KAMU (State Bundle)' : selectedBroker}</span> | Date: <span className="text-white font-semibold">{selectedDate}</span>
        </div>
      </footer>
    </div>
  );
};
