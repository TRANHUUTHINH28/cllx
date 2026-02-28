import React, { useState, useEffect, useRef, useMemo } from 'react';
import { 
  LineChart, 
  Line, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  Legend, 
  ResponsiveContainer 
} from 'recharts';
import { 
  Play, 
  Pause, 
  RotateCcw, 
  Settings2, 
  Activity, 
  Zap, 
  TrendingUp, 
  Info
} from 'lucide-react';

// --- Types ---
interface SimulationState {
  x: number; // Displacement (m)
  v: number; // Velocity (m/s)
  t: number; // Time (s)
}

interface DataPoint {
  t: number;
  x: number;
  v: number;
  a: number;
  U: number;
  K: number;
  E: number;
}

type GraphType = 'x' | 'v' | 'a' | 'U' | 'K' | 'E' | 'xv' | 'av' | 'xa' | 'Ux' | 'Kv' | 'UK';

// --- Constants ---
const WINDOW_SIZE = 2; // Fixed window of 2 seconds to see ~3 periods clearly
const MAX_DATA_POINTS = 2000;
const DT = 0.016; // Time step (approx 60fps)

export default function SpringOscillationSimulation() {
  // --- Parameters ---
  const [m, setM] = useState(0.5); // Mass (kg)
  const [k, setK] = useState(50); // Spring constant (N/m)
  const [b, setB] = useState(0.5); // Damping coefficient (Ns/m)
  const [initialA, setInitialA] = useState(0.15); // Initial displacement (m)
  const [initialPhase, setInitialPhase] = useState(-Math.PI / 2); // Default to equilibrium start
  const [useFriction, setUseFriction] = useState(false);
  const [normalizeGraphs, setNormalizeGraphs] = useState(true);
  
  // --- Simulation State ---
  const [isRunning, setIsRunning] = useState(false);
  const [state, setState] = useState<SimulationState>({ x: 0.15, v: 0, t: 0 });
  const [history, setHistory] = useState<DataPoint[]>([]);
  const [graphType, setGraphType] = useState<GraphType>('x');
  
  const requestRef = useRef<number>(null);
  const stateRef = useRef<SimulationState>({ x: 0.15, v: 0, t: 0 });
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const phasorCanvasRef = useRef<HTMLCanvasElement>(null);
  const lastTimeRef = useRef<number>(0);
  const accumulatorRef = useRef<number>(0);
  const lastHistorySimTimeRef = useRef<number>(0);

  // --- Derived Values ---
  const omega = useMemo(() => Math.sqrt(k / m), [k, m]);
  const period = useMemo(() => 2 * Math.PI / omega, [omega]);
  
  // Calculate initial state based on amplitude and phase
  // x = A * cos(phi)
  // v = -omega * A * sin(phi)
  const getInitialState = () => ({
    x: initialA * Math.cos(initialPhase),
    v: -omega * initialA * Math.sin(initialPhase),
    t: 0
  });
  const currentA = state.x;
  const currentV = state.v;
  const currentAcc = (-k * state.x - (useFriction ? b : 0) * state.v) / m;
  const currentU = 0.5 * k * Math.pow(state.x, 2);
  const currentK = 0.5 * m * Math.pow(state.v, 2);
  const currentE = currentU + currentK;

  // --- Physics Solver (RK4) ---
  const getAcc = (x: number, v: number) => {
    const damping = useFriction ? b : 0;
    return (-k * x - damping * v) / m;
  };

  const step = (curr: SimulationState, dt: number): SimulationState => {
    const k1x = curr.v;
    const k1v = getAcc(curr.x, curr.v);

    const k2x = curr.v + 0.5 * dt * k1v;
    const k2v = getAcc(curr.x + 0.5 * dt * k1x, curr.v + 0.5 * dt * k1v);

    const k3x = curr.v + 0.5 * dt * k2v;
    const k3v = getAcc(curr.x + 0.5 * dt * k2x, curr.v + 0.5 * dt * k2v);

    const k4x = curr.v + dt * k3v;
    const k4v = getAcc(curr.x + dt * k3x, curr.v + dt * k3v);

    return {
      x: curr.x + (dt / 6) * (k1x + 2 * k2x + 2 * k3x + k4x),
      v: curr.v + (dt / 6) * (k1v + 2 * k2v + 2 * k3v + k4v),
      t: curr.t + dt
    };
  };

  // --- Animation Loop ---
  const animate = (time: number) => {
    if (!lastTimeRef.current) {
      lastTimeRef.current = time;
      requestRef.current = requestAnimationFrame(animate);
      return;
    }

    const deltaTime = (time - lastTimeRef.current) / 1000; // in seconds
    lastTimeRef.current = time;

    if (isRunning) {
      // Fixed Timestep Accumulator to ensure simulation speed matches real time
      // regardless of frame rate, and to maintain numerical stability.
      accumulatorRef.current += deltaTime;
      
      // Prevent "spiral of death" if the tab is inactive or lagging heavily
      if (accumulatorRef.current > 0.2) accumulatorRef.current = 0.2;

      const PHYSICS_DT = 0.001; // 1ms step for high precision
      const RECORD_INTERVAL = 0.01; // Record a data point every 10ms of simulation time
      let updated = false;

      while (accumulatorRef.current >= PHYSICS_DT) {
        stateRef.current = step(stateRef.current, PHYSICS_DT);
        accumulatorRef.current -= PHYSICS_DT;
        
        // Record data point at fixed simulation time intervals for perfect periodicity
        if (stateRef.current.t - lastHistorySimTimeRef.current >= RECORD_INTERVAL) {
          const currentState = stateRef.current;
          const acc = getAcc(currentState.x, currentState.v);
          const U = 0.5 * k * Math.pow(currentState.x, 2);
          const K = 0.5 * m * Math.pow(currentState.v, 2);
          
          const theoreticalE = 0.5 * k * Math.pow(initialA, 2);
          
          const newDataPoint: DataPoint = {
            t: currentState.t,
            x: currentState.x,
            v: currentState.v,
            a: acc,
            U: U,
            K: K,
            E: useFriction ? (U + K) : theoreticalE
          };

          setHistory(prev => {
            const next = [...prev, newDataPoint];
            // Keep all data from t=0, with a reasonable safety limit for long runs
            if (next.length > 5000) return next.slice(1); 
            return next;
          });
          lastHistorySimTimeRef.current = currentState.t;
        }
        updated = true;
      }

      if (updated) {
        setState(stateRef.current);
        draw(stateRef.current.x);
      }
    } else {
      // If paused, just keep drawing the current state
      draw(stateRef.current.x);
      lastTimeRef.current = 0; 
    }
    
    requestRef.current = requestAnimationFrame(animate);
  };

  useEffect(() => {
    requestRef.current = requestAnimationFrame(animate);
    return () => {
      if (requestRef.current) cancelAnimationFrame(requestRef.current);
    };
  }, [isRunning, k, m, b, useFriction, initialPhase]);

  // --- Drawing ---
  const draw = (currentX: number) => {
    const canvas = canvasRef.current;
    const pCanvas = phasorCanvasRef.current;
    if (!canvas || !pCanvas) return;
    
    const ctx = canvas.getContext('2d');
    const pCtx = pCanvas.getContext('2d');
    if (!ctx || !pCtx) return;

    // --- Main Simulation Canvas ---
    const width = canvas.width;
    const height = canvas.height;
    const centerX = width / 2;
    const baseCenterY = height / 2;
    const scale = 400; // pixels per meter

    ctx.clearRect(0, 0, width, height);

    // 1. Draw Ground
    const groundY = baseCenterY + 40;
    const groundGradient = ctx.createLinearGradient(0, groundY, 0, height);
    groundGradient.addColorStop(0, '#cbd5e1');
    groundGradient.addColorStop(0.05, '#94a3b8');
    groundGradient.addColorStop(1, '#475569');
    
    ctx.fillStyle = groundGradient;
    ctx.fillRect(0, groundY, width, height - groundY);
    
    ctx.strokeStyle = '#334155';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(0, groundY);
    ctx.lineTo(width, groundY);
    ctx.stroke();

    // 2. Setup Mass and Spring
    const massSize = 40;
    const massY = groundY - massSize;
    const springCenterY = massY + massSize / 2;

    // 3. Draw Wall
    const wallX = 40;
    const wallWidth = 25;
    const wallHeight = 140;
    const wallY = groundY - wallHeight;
    
    const wallGradient = ctx.createLinearGradient(wallX, 0, wallX + wallWidth, 0);
    wallGradient.addColorStop(0, '#334155');
    wallGradient.addColorStop(0.4, '#64748b');
    wallGradient.addColorStop(1, '#1e293b');
    
    ctx.fillStyle = wallGradient;
    ctx.fillRect(wallX, wallY, wallWidth, wallHeight);

    // 4. Draw Equilibrium Marker
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = '#ef4444';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(centerX, wallY);
    ctx.lineTo(centerX, groundY);
    ctx.stroke();
    ctx.setLineDash([]);
    
    ctx.fillStyle = '#ef4444';
    ctx.font = 'bold 11px Inter';
    ctx.textAlign = 'center';
    ctx.fillText('VTCB (x=0)', centerX, groundY + 15);

    // 5. Draw Spring
    const springStartX = wallX + wallWidth;
    const springEndX = centerX + currentX * scale - massSize / 2;
    const numCoils = 30;
    const springRadius = 14;
    const effectiveSpringEndX = Math.max(springStartX + 15, springEndX);
    const coilStep = (effectiveSpringEndX - springStartX) / numCoils;
    
    const springGradient = ctx.createLinearGradient(0, springCenterY - springRadius, 0, springCenterY + springRadius);
    springGradient.addColorStop(0, '#64748b');
    springGradient.addColorStop(0.5, '#f1f5f9');
    springGradient.addColorStop(1, '#334155');

    for (let i = 0; i < numCoils; i++) {
        const x = springStartX + i * coilStep;
        ctx.strokeStyle = '#94a3b8';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.ellipse(x + coilStep/2, springCenterY, Math.abs(coilStep/2), springRadius, 0, Math.PI * 1.5, Math.PI * 0.5, false);
        ctx.stroke();
    }
    
    ctx.strokeStyle = springGradient;
    ctx.lineWidth = 3;
    for (let i = 0; i < numCoils; i++) {
        const x = springStartX + i * coilStep;
        ctx.beginPath();
        ctx.ellipse(x + coilStep/2, springCenterY, Math.abs(coilStep/2), springRadius, 0, Math.PI * 0.5, Math.PI * 1.5, false);
        ctx.stroke();
    }

    // 6. Draw Mass
    const massX = centerX + currentX * scale - massSize / 2;
    ctx.fillStyle = 'rgba(0,0,0,0.2)';
    ctx.beginPath();
    ctx.ellipse(massX + massSize/2, groundY, massSize/2 + 8, 4, 0, 0, Math.PI * 2);
    ctx.fill();

    const blockGradient = ctx.createLinearGradient(massX, massY, massX + massSize, massY + massSize);
    blockGradient.addColorStop(0, '#0ea5e9');
    blockGradient.addColorStop(0.5, '#0284c7');
    blockGradient.addColorStop(1, '#0369a1');
    
    ctx.fillStyle = blockGradient;
    ctx.fillRect(massX, massY, massSize, massSize);
    ctx.fillStyle = 'rgba(255,255,255,0.2)';
    ctx.fillRect(massX, massY, massSize, 3);
    ctx.strokeStyle = '#075985';
    ctx.lineWidth = 2;
    ctx.strokeRect(massX, massY, massSize, massSize);

    ctx.fillStyle = 'white';
    ctx.font = 'bold 12px Inter';
    ctx.textAlign = 'center';
    ctx.fillText(`${m}kg`, massX + massSize/2, springCenterY + 5);

    // --- Phasor Diagram Canvas ---
    const pW = pCanvas.width;
    const pH = pCanvas.height;
    const pCX = pW / 2;
    const pCY = pH / 2;
    const pRadius = 80;

    pCtx.clearRect(0, 0, pW, pH);

    // Circle
    pCtx.strokeStyle = '#e2e8f0';
    pCtx.lineWidth = 1;
    pCtx.beginPath();
    pCtx.arc(pCX, pCY, pRadius, 0, Math.PI * 2);
    pCtx.stroke();

    // Axes
    pCtx.setLineDash([2, 2]);
    pCtx.beginPath();
    pCtx.moveTo(pCX - pRadius - 20, pCY);
    pCtx.lineTo(pCX + pRadius + 20, pCY);
    pCtx.moveTo(pCX, pCY - pRadius - 20);
    pCtx.lineTo(pCX, pCY + pRadius + 20);
    pCtx.stroke();
    pCtx.setLineDash([]);

    // Calculate current phase for phasor
    // In SHM: x = A cos(phi_current)
    // We can derive phi_current from x and v
    // x/A = cos(phi), -v/(omega*A) = sin(phi)
    const phi_current = Math.atan2(-stateRef.current.v / (omega * initialA), stateRef.current.x / initialA);

    // Vector
    const vx = pCX + Math.cos(phi_current) * pRadius;
    const vy = pCY - Math.sin(phi_current) * pRadius; // Canvas Y is inverted

    pCtx.strokeStyle = '#0ea5e9';
    pCtx.lineWidth = 3;
    pCtx.beginPath();
    pCtx.moveTo(pCX, pCY);
    pCtx.lineTo(vx, vy);
    pCtx.stroke();

    // Arrow head
    const angle = Math.atan2(vy - pCY, vx - pCX);
    pCtx.beginPath();
    pCtx.moveTo(vx, vy);
    pCtx.lineTo(vx - 10 * Math.cos(angle - Math.PI / 6), vy - 10 * Math.sin(angle - Math.PI / 6));
    pCtx.lineTo(vx - 10 * Math.cos(angle + Math.PI / 6), vy - 10 * Math.sin(angle + Math.PI / 6));
    pCtx.closePath();
    pCtx.fillStyle = '#0ea5e9';
    pCtx.fill();

    // Projection line
    pCtx.setLineDash([3, 3]);
    pCtx.strokeStyle = '#ef4444';
    pCtx.beginPath();
    pCtx.moveTo(vx, vy);
    pCtx.lineTo(vx, pCY);
    pCtx.stroke();
    pCtx.setLineDash([]);

    pCtx.fillStyle = '#ef4444';
    pCtx.beginPath();
    pCtx.arc(vx, pCY, 4, 0, Math.PI * 2);
    pCtx.fill();

    pCtx.fillStyle = '#64748b';
    pCtx.font = '10px Inter';
    pCtx.fillText('x', pCX + pRadius + 10, pCY + 15);
    pCtx.fillText('v', pCX + 5, pCY - pRadius - 5);
  };

  // --- Handlers ---
  const handleReset = () => {
    setIsRunning(false);
    const newState = getInitialState();
    stateRef.current = newState;
    setState(newState);
    setHistory([]);
    lastTimeRef.current = 0;
    accumulatorRef.current = 0;
    lastHistorySimTimeRef.current = 0;
  };

  const toggleRunning = () => setIsRunning(!isRunning);

  useEffect(() => {
    handleReset();
  }, [initialA, initialPhase, k, m]);

  // --- Render Helpers ---
  const renderGraph = () => {
    // Prepare data for comparative graphs with mandatory normalization
    const processedHistory = history.map(d => {
      const isComparative = ['xv', 'av', 'xa', 'Ux', 'Kv', 'UK'].includes(graphType);
      
      if (normalizeGraphs || isComparative) {
        // Normalize each value to [-1, 1] range based on theoretical maximums
        const vMax = omega * initialA || 1;
        const aMax = Math.pow(omega, 2) * initialA || 1;
        const eMax = 0.5 * k * Math.pow(initialA, 2) || 1;
        
        return {
          ...d,
          x: d.x / initialA,
          v: d.v / vMax,
          a: d.a / aMax,
          U: d.U / eMax,
          K: d.K / eMax,
          E: d.E / eMax
        };
      }
      return d;
    });

    const commonProps = {
      data: processedHistory,
      margin: { top: 10, right: 30, left: 10, bottom: 10 },
    };

    // Calculate ticks based on T/4
    const quarterPeriod = period / 4;
    const ticks = [];
    for (let i = 0; i * quarterPeriod <= WINDOW_SIZE + 0.1; i++) {
      ticks.push(i * quarterPeriod);
    }

    const formatT = (val: number) => {
      if (val === 0) return "0";
      const i = Math.round(val / quarterPeriod);
      if (i === 1) return "T/4";
      if (i === 2) return "T/2";
      if (i === 3) return "3T/4";
      if (i === 4) return "T";
      if (i % 4 === 0) return `${i / 4}T`;
      return `${i}T/4`;
    };

    // Fixed X-axis domain from 0 to WINDOW_SIZE to prevent scrolling and compression
    const xDomain = [0, WINDOW_SIZE];

    switch (graphType) {
      case 'x':
        return (
          <ResponsiveContainer width="100%" height={300}>
            <LineChart {...commonProps}>
              <CartesianGrid strokeDasharray="3 3" vertical={true} stroke="#e2e8f0" />
              <XAxis 
                dataKey="t" 
                type="number"
                domain={xDomain}
                allowDataOverflow={true}
                ticks={ticks}
                tickFormatter={formatT}
                label={{ value: 't', position: 'insideBottomRight', offset: -5 }} 
              />
              <YAxis label={{ value: 'x (m)', angle: -90, position: 'insideLeft' }} domain={['auto', 'auto']} />
              <Tooltip labelFormatter={(val) => `t = ${Number(val).toFixed(3)}s`} />
              <Line type="monotone" dataKey="x" stroke="#0ea5e9" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        );
      case 'v':
        return (
          <ResponsiveContainer width="100%" height={300}>
            <LineChart {...commonProps}>
              <CartesianGrid strokeDasharray="3 3" vertical={true} stroke="#e2e8f0" />
              <XAxis 
                dataKey="t" 
                type="number"
                domain={xDomain}
                allowDataOverflow={true}
                ticks={ticks}
                tickFormatter={formatT}
                label={{ value: 't', position: 'insideBottomRight', offset: -5 }} 
              />
              <YAxis label={{ value: 'v (m/s)', angle: -90, position: 'insideLeft' }} />
              <Tooltip labelFormatter={(val) => `t = ${Number(val).toFixed(3)}s`} />
              <Line type="monotone" dataKey="v" stroke="#10b981" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        );
      case 'a':
        return (
          <ResponsiveContainer width="100%" height={300}>
            <LineChart {...commonProps}>
              <CartesianGrid strokeDasharray="3 3" vertical={true} stroke="#e2e8f0" />
              <XAxis 
                dataKey="t" 
                type="number"
                domain={xDomain}
                allowDataOverflow={true}
                ticks={ticks}
                tickFormatter={formatT}
                label={{ value: 't', position: 'insideBottomRight', offset: -5 }} 
              />
              <YAxis label={{ value: 'a (m/s²)', angle: -90, position: 'insideLeft' }} />
              <Tooltip labelFormatter={(val) => `t = ${Number(val).toFixed(3)}s`} />
              <Line type="monotone" dataKey="a" stroke="#f59e0b" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        );
      case 'U':
        return (
          <ResponsiveContainer width="100%" height={300}>
            <LineChart {...commonProps}>
              <CartesianGrid strokeDasharray="3 3" vertical={true} stroke="#e2e8f0" />
              <XAxis 
                dataKey="t" 
                type="number"
                domain={xDomain}
                allowDataOverflow={true}
                ticks={ticks}
                tickFormatter={formatT}
                label={{ value: 't', position: 'insideBottomRight', offset: -5 }} 
              />
              <YAxis label={{ value: 'U (J)', angle: -90, position: 'insideLeft' }} />
              <Tooltip labelFormatter={(val) => `t = ${Number(val).toFixed(3)}s`} />
              <Line type="monotone" dataKey="U" stroke="#8b5cf6" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        );
      case 'K':
        return (
          <ResponsiveContainer width="100%" height={300}>
            <LineChart {...commonProps}>
              <CartesianGrid strokeDasharray="3 3" vertical={true} stroke="#e2e8f0" />
              <XAxis 
                dataKey="t" 
                type="number"
                domain={xDomain}
                allowDataOverflow={true}
                ticks={ticks}
                tickFormatter={formatT}
                label={{ value: 't', position: 'insideBottomRight', offset: -5 }} 
              />
              <YAxis label={{ value: 'K (J)', angle: -90, position: 'insideLeft' }} />
              <Tooltip labelFormatter={(val) => `t = ${Number(val).toFixed(3)}s`} />
              <Line type="monotone" dataKey="K" stroke="#ec4899" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        );
      case 'E':
        return (
          <ResponsiveContainer width="100%" height={300}>
            <LineChart {...commonProps}>
              <CartesianGrid strokeDasharray="3 3" vertical={true} stroke="#e2e8f0" />
              <XAxis 
                dataKey="t" 
                type="number"
                domain={xDomain}
                allowDataOverflow={true}
                ticks={ticks}
                tickFormatter={formatT}
                label={{ value: 't', position: 'insideBottomRight', offset: -5 }} 
              />
              <YAxis label={{ value: 'E (J)', angle: -90, position: 'insideLeft' }} domain={['auto', 'auto']} />
              <Tooltip labelFormatter={(val) => `t = ${Number(val).toFixed(3)}s`} />
              <Line type="monotone" dataKey="E" stroke="#334155" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        );
      case 'xv':
        return (
          <ResponsiveContainer width="100%" height={350}>
            <LineChart {...commonProps}>
              <CartesianGrid strokeDasharray="3 3" vertical={true} stroke="#e2e8f0" />
              <XAxis 
                dataKey="t" 
                type="number"
                domain={xDomain}
                allowDataOverflow={true}
                ticks={ticks}
                tickFormatter={formatT}
                label={{ value: 't', position: 'insideBottomRight', offset: -5 }} 
              />
              <YAxis domain={[-1.1, 1.1]} label={{ value: 'Chuẩn hóa', angle: -90, position: 'insideLeft' }} />
              <Tooltip labelFormatter={(val) => `t = ${Number(val).toFixed(3)}s`} />
              <Legend verticalAlign="top" height={36}/>
              <Line name="Li độ x (đã chuẩn hóa)" type="monotone" dataKey="x" stroke="#0ea5e9" strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line name="Vận tốc v (đã chuẩn hóa)" type="monotone" dataKey="v" stroke="#10b981" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        );
      case 'av':
        return (
          <ResponsiveContainer width="100%" height={350}>
            <LineChart {...commonProps}>
              <CartesianGrid strokeDasharray="3 3" vertical={true} stroke="#e2e8f0" />
              <XAxis 
                dataKey="t" 
                type="number"
                domain={xDomain}
                allowDataOverflow={true}
                ticks={ticks}
                tickFormatter={formatT}
                label={{ value: 't', position: 'insideBottomRight', offset: -5 }} 
              />
              <YAxis domain={[-1.1, 1.1]} label={{ value: 'Chuẩn hóa', angle: -90, position: 'insideLeft' }} />
              <Tooltip labelFormatter={(val) => `t = ${Number(val).toFixed(3)}s`} />
              <Legend verticalAlign="top" height={36}/>
              <Line name="Gia tốc a (đã chuẩn hóa)" type="monotone" dataKey="a" stroke="#f59e0b" strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line name="Vận tốc v (đã chuẩn hóa)" type="monotone" dataKey="v" stroke="#10b981" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        );
      case 'xa':
        return (
          <ResponsiveContainer width="100%" height={350}>
            <LineChart {...commonProps}>
              <CartesianGrid strokeDasharray="3 3" vertical={true} stroke="#e2e8f0" />
              <XAxis 
                dataKey="t" 
                type="number"
                domain={xDomain}
                allowDataOverflow={true}
                ticks={ticks}
                tickFormatter={formatT}
                label={{ value: 't', position: 'insideBottomRight', offset: -5 }} 
              />
              <YAxis domain={[-1.1, 1.1]} label={{ value: 'Chuẩn hóa', angle: -90, position: 'insideLeft' }} />
              <Tooltip labelFormatter={(val) => `t = ${Number(val).toFixed(3)}s`} />
              <Legend verticalAlign="top" height={36}/>
              <Line name="Li độ x (đã chuẩn hóa)" type="monotone" dataKey="x" stroke="#0ea5e9" strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line name="Gia tốc a (đã chuẩn hóa)" type="monotone" dataKey="a" stroke="#f59e0b" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        );
      case 'Ux':
        return (
          <ResponsiveContainer width="100%" height={350}>
            <LineChart {...commonProps}>
              <CartesianGrid strokeDasharray="3 3" vertical={true} stroke="#e2e8f0" />
              <XAxis 
                dataKey="t" 
                type="number"
                domain={xDomain}
                allowDataOverflow={true}
                ticks={ticks}
                tickFormatter={formatT}
                label={{ value: 't', position: 'insideBottomRight', offset: -5 }} 
              />
              <YAxis domain={[-1.1, 1.1]} label={{ value: 'Chuẩn hóa', angle: -90, position: 'insideLeft' }} />
              <Tooltip labelFormatter={(val) => `t = ${Number(val).toFixed(3)}s`} />
              <Legend verticalAlign="top" height={36}/>
              <Line name="Thế năng U (đã chuẩn hóa)" type="monotone" dataKey="U" stroke="#8b5cf6" strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line name="Li độ x (đã chuẩn hóa)" type="monotone" dataKey="x" stroke="#0ea5e9" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        );
      case 'Kv':
        return (
          <ResponsiveContainer width="100%" height={350}>
            <LineChart {...commonProps}>
              <CartesianGrid strokeDasharray="3 3" vertical={true} stroke="#e2e8f0" />
              <XAxis 
                dataKey="t" 
                type="number"
                domain={xDomain}
                allowDataOverflow={true}
                ticks={ticks}
                tickFormatter={formatT}
                label={{ value: 't', position: 'insideBottomRight', offset: -5 }} 
              />
              <YAxis domain={[-1.1, 1.1]} label={{ value: 'Chuẩn hóa', angle: -90, position: 'insideLeft' }} />
              <Tooltip labelFormatter={(val) => `t = ${Number(val).toFixed(3)}s`} />
              <Legend verticalAlign="top" height={36}/>
              <Line name="Động năng K (đã chuẩn hóa)" type="monotone" dataKey="K" stroke="#ec4899" strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line name="Vận tốc v (đã chuẩn hóa)" type="monotone" dataKey="v" stroke="#10b981" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        );
      case 'UK':
        return (
          <ResponsiveContainer width="100%" height={350}>
            <LineChart {...commonProps}>
              <CartesianGrid strokeDasharray="3 3" vertical={true} stroke="#e2e8f0" />
              <XAxis 
                dataKey="t" 
                type="number"
                domain={xDomain}
                allowDataOverflow={true}
                ticks={ticks}
                tickFormatter={formatT}
                label={{ value: 't', position: 'insideBottomRight', offset: -5 }} 
              />
              <YAxis domain={[-0.1, 1.1]} label={{ value: 'Chuẩn hóa', angle: -90, position: 'insideLeft' }} />
              <Tooltip labelFormatter={(val) => `t = ${Number(val).toFixed(3)}s`} />
              <Legend verticalAlign="top" height={36}/>
              <Line name="Thế năng U (đã chuẩn hóa)" type="monotone" dataKey="U" stroke="#8b5cf6" strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line name="Động năng K (đã chuẩn hóa)" type="monotone" dataKey="K" stroke="#ec4899" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        );
      default:
        return null;
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 p-4 md:p-8 font-sans text-slate-900">
      <div className="max-w-7xl mx-auto space-y-6">
        
        {/* Header */}
        <header className="bg-white p-6 rounded-2xl shadow-sm border border-slate-200">
          <h1 className="text-3xl font-bold tracking-tight text-slate-900">Mô phỏng Con lắc Lò xo</h1>
          <p className="text-slate-500 mt-1">Vật lý 11 - Chương trình GDPT 2018</p>
        </header>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          
          {/* Controls Panel */}
          <aside className="lg:col-span-4 space-y-6">
            <section className="bg-white p-6 rounded-2xl shadow-sm border border-slate-200">
              <div className="flex items-center gap-2 mb-6 text-slate-800 font-bold text-lg border-b pb-2">
                <Settings2 size={20} className="text-sky-500" />
                Thông số hệ thống
              </div>
              
              <div className="space-y-6">
                <div>
                  <div className="flex justify-between mb-2">
                    <label className="text-sm font-medium text-slate-600">Khối lượng m (kg)</label>
                    <span className="text-sm font-bold text-sky-600">{m} kg</span>
                  </div>
                  <input 
                    type="range" min="0.1" max="2" step="0.1" value={m} 
                    onChange={(e) => setM(parseFloat(e.target.value))}
                    className="w-full h-2 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-sky-500"
                  />
                </div>

                <div>
                  <div className="flex justify-between mb-2">
                    <label className="text-sm font-medium text-slate-600">Độ cứng k (N/m)</label>
                    <span className="text-sm font-bold text-sky-600">{k} N/m</span>
                  </div>
                  <input 
                    type="range" min="10" max="200" step="5" value={k} 
                    onChange={(e) => setK(parseFloat(e.target.value))}
                    className="w-full h-2 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-sky-500"
                  />
                </div>

                <div>
                  <div className="flex justify-between mb-2">
                    <label className="text-sm font-medium text-slate-600">Biên độ ban đầu A (m)</label>
                    <span className="text-sm font-bold text-sky-600">{initialA} m</span>
                  </div>
                  <input 
                    type="range" min="0" max="0.2" step="0.01" value={initialA} 
                    onChange={(e) => setInitialA(parseFloat(e.target.value))}
                    className="w-full h-2 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-sky-500"
                  />
                </div>

                <div>
                  <div className="flex justify-between mb-2">
                    <label className="text-sm font-medium text-slate-600">Pha ban đầu φ (rad)</label>
                    <span className="text-sm font-bold text-sky-600">{(initialPhase / Math.PI).toFixed(2)}π</span>
                  </div>
                  <input 
                    type="range" min={-Math.PI} max={Math.PI} step={Math.PI/12} value={initialPhase} 
                    onChange={(e) => setInitialPhase(parseFloat(e.target.value))}
                    className="w-full h-2 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-sky-500"
                  />
                  <div className="flex justify-between mt-1 text-[10px] text-slate-400">
                    <span>-π</span>
                    <span>0</span>
                    <span>π</span>
                  </div>
                </div>

                <div className="pt-4 border-t">
                  <div className="flex items-center justify-between mb-4">
                    <label className="text-sm font-bold text-slate-700">Ma sát (Lực cản)</label>
                    <button 
                      onClick={() => setUseFriction(!useFriction)}
                      className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors ${useFriction ? 'bg-sky-500' : 'bg-slate-300'}`}
                    >
                      <span className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${useFriction ? 'translate-x-6' : 'translate-x-1'}`} />
                    </button>
                  </div>
                  
                  {useFriction && (
                    <div className="animate-in fade-in slide-in-from-top-2 duration-300">
                      <div className="flex justify-between mb-2">
                        <label className="text-sm font-medium text-slate-600">Hệ số cản b (Ns/m)</label>
                        <span className="text-sm font-bold text-sky-600">{b} Ns/m</span>
                      </div>
                      <input 
                        type="range" min="0" max="5" step="0.1" value={b} 
                        onChange={(e) => setB(parseFloat(e.target.value))}
                        className="w-full h-2 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-sky-500"
                      />
                    </div>
                  )}
                </div>
              </div>
            </section>

            <section className="bg-white p-6 rounded-2xl shadow-sm border border-slate-200">
              <div className="flex items-center gap-2 mb-4 text-slate-800 font-bold text-lg border-b pb-2">
                <Info size={20} className="text-sky-500" />
                Tính toán lý thuyết
              </div>
              <div className="grid grid-cols-2 gap-4">
                <div className="p-3 bg-slate-50 rounded-xl border border-slate-100">
                  <p className="text-xs text-slate-500 uppercase font-bold tracking-wider">Tần số góc ω</p>
                  <p className="text-lg font-mono font-bold text-sky-600">{omega.toFixed(2)} <span className="text-xs font-normal">rad/s</span></p>
                </div>
                <div className="p-3 bg-slate-50 rounded-xl border border-slate-100">
                  <p className="text-xs text-slate-500 uppercase font-bold tracking-wider">Chu kỳ T</p>
                  <p className="text-lg font-mono font-bold text-sky-600">{period.toFixed(2)} <span className="text-xs font-normal">s</span></p>
                </div>
                <div className="p-3 bg-slate-50 rounded-xl border border-slate-100 col-span-2">
                  <p className="text-xs text-slate-500 uppercase font-bold tracking-wider">Cơ năng E</p>
                  <p className="text-lg font-mono font-bold text-sky-600">{currentE.toFixed(4)} <span className="text-xs font-normal">J</span></p>
                </div>
              </div>
            </section>
          </aside>

          {/* Main Simulation Area */}
          <main className="lg:col-span-8 space-y-6">
            
            {/* Visualizer */}
            <section className="bg-white p-6 rounded-2xl shadow-sm border border-slate-200 overflow-hidden">
              <div className="flex items-center justify-between mb-4">
                <div className="flex items-center gap-2 text-slate-800 font-bold text-lg">
                  <Activity size={20} className="text-sky-500" />
                  Mô phỏng trực quan
                </div>
                <div className="flex gap-4 text-xs font-mono">
                  <span className="text-sky-600">x: {state.x.toFixed(3)}m</span>
                  <span className="text-emerald-600">v: {state.v.toFixed(3)}m/s</span>
                  <span className="text-amber-600">a: {currentAcc.toFixed(3)}m/s²</span>
                </div>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
                <div className="md:col-span-3 relative bg-slate-50 rounded-xl border border-slate-100 h-64 overflow-hidden">
                  <canvas 
                    ref={canvasRef} 
                    width={600} 
                    height={256} 
                    className="w-full h-full"
                  />
                </div>
                <div className="relative bg-slate-50 rounded-xl border border-slate-100 h-64 flex flex-col items-center justify-center p-2">
                  <p className="text-[10px] font-bold text-slate-400 uppercase mb-2">Véc tơ quay</p>
                  <canvas 
                    ref={phasorCanvasRef} 
                    width={180} 
                    height={180} 
                    className="w-full aspect-square"
                  />
                  <p className="text-[10px] text-slate-400 mt-2 text-center">Biểu diễn pha dao động</p>
                </div>
              </div>

              {/* Control Buttons moved here */}
              <div className="flex items-center justify-center gap-4 mt-6 pt-6 border-t border-slate-100">
                <button 
                  onClick={toggleRunning}
                  className={`flex items-center gap-2 px-8 py-3 rounded-full font-bold transition-all ${
                    isRunning 
                    ? 'bg-amber-100 text-amber-700 hover:bg-amber-200' 
                    : 'bg-emerald-600 text-white hover:bg-emerald-700 shadow-lg shadow-emerald-200'
                  }`}
                >
                  {isRunning ? <Pause size={22} /> : <Play size={22} />}
                  {isRunning ? 'Tạm dừng' : 'Bắt đầu mô phỏng'}
                </button>
                <button 
                  onClick={handleReset}
                  className="flex items-center gap-2 px-8 py-3 rounded-full bg-slate-100 text-slate-700 font-bold hover:bg-slate-200 transition-all"
                >
                  <RotateCcw size={22} />
                  Đặt lại
                </button>
              </div>
            </section>

            {/* Graphs */}
            <section className="bg-white p-6 rounded-2xl shadow-sm border border-slate-200">
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-6">
                <div className="flex items-center gap-2 text-slate-800 font-bold text-lg">
                  <TrendingUp size={20} className="text-sky-500" />
                  Đồ thị động học & Năng lượng
                </div>
                <div className="flex flex-wrap items-center gap-3">
                  {['xv', 'av', 'xa', 'Ux', 'Kv', 'UK'].includes(graphType) && (
                    <div className="text-[10px] font-bold text-sky-600 bg-sky-50 px-2 py-1 rounded border border-sky-100 uppercase tracking-wider">
                      Tự động chuẩn hóa biên độ
                    </div>
                  )}
                  {['x', 'v', 'a', 'U', 'K', 'E'].includes(graphType) && (
                    <label className="flex items-center gap-2 text-xs font-medium text-slate-500 mr-2 cursor-pointer">
                      <input 
                        type="checkbox" 
                        checked={normalizeGraphs} 
                        onChange={() => setNormalizeGraphs(!normalizeGraphs)}
                        className="rounded text-sky-500"
                      />
                      Chuẩn hóa đơn vị
                    </label>
                  )}
                  <div className="flex flex-wrap gap-2">
                    <button 
                      onClick={() => setGraphType('x')}
                      className={`px-3 py-1.5 text-xs font-bold rounded-lg transition-all ${graphType === 'x' ? 'bg-sky-500 text-white' : 'bg-slate-100 text-slate-600 hover:bg-slate-200'}`}
                    >
                      Li độ x
                    </button>
                    <button 
                      onClick={() => setGraphType('v')}
                      className={`px-3 py-1.5 text-xs font-bold rounded-lg transition-all ${graphType === 'v' ? 'bg-emerald-500 text-white' : 'bg-slate-100 text-slate-600 hover:bg-slate-200'}`}
                    >
                      Vận tốc v
                    </button>
                    <button 
                      onClick={() => setGraphType('a')}
                      className={`px-3 py-1.5 text-xs font-bold rounded-lg transition-all ${graphType === 'a' ? 'bg-amber-500 text-white' : 'bg-slate-100 text-slate-600 hover:bg-slate-200'}`}
                    >
                      Gia tốc a
                    </button>
                    <button 
                      onClick={() => setGraphType('U')}
                      className={`px-3 py-1.5 text-xs font-bold rounded-lg transition-all ${graphType === 'U' ? 'bg-violet-500 text-white' : 'bg-slate-100 text-slate-600 hover:bg-slate-200'}`}
                    >
                      Thế năng U
                    </button>
                    <button 
                      onClick={() => setGraphType('K')}
                      className={`px-3 py-1.5 text-xs font-bold rounded-lg transition-all ${graphType === 'K' ? 'bg-pink-500 text-white' : 'bg-slate-100 text-slate-600 hover:bg-slate-200'}`}
                    >
                      Động năng K
                    </button>
                    <button 
                      onClick={() => setGraphType('E')}
                      className={`px-3 py-1.5 text-xs font-bold rounded-lg transition-all ${graphType === 'E' ? 'bg-slate-600 text-white' : 'bg-slate-100 text-slate-600 hover:bg-slate-200'}`}
                    >
                      Cơ năng E
                    </button>
                  </div>
                  <div className="flex flex-wrap gap-2 border-l pl-3 border-slate-200">
                    <button 
                      onClick={() => setGraphType('xv')}
                      className={`px-3 py-1.5 text-xs font-bold rounded-lg transition-all ${graphType === 'xv' ? 'bg-sky-700 text-white' : 'bg-sky-50 text-sky-700 hover:bg-sky-100'}`}
                    >
                      x & v
                    </button>
                    <button 
                      onClick={() => setGraphType('av')}
                      className={`px-3 py-1.5 text-xs font-bold rounded-lg transition-all ${graphType === 'av' ? 'bg-sky-700 text-white' : 'bg-sky-50 text-sky-700 hover:bg-sky-100'}`}
                    >
                      v & a
                    </button>
                    <button 
                      onClick={() => setGraphType('xa')}
                      className={`px-3 py-1.5 text-xs font-bold rounded-lg transition-all ${graphType === 'xa' ? 'bg-sky-700 text-white' : 'bg-sky-50 text-sky-700 hover:bg-sky-100'}`}
                    >
                      x & a
                    </button>
                  </div>
                  <div className="flex flex-wrap gap-2 border-l pl-3 border-slate-200">
                    <button 
                      onClick={() => setGraphType('Ux')}
                      className={`px-3 py-1.5 text-xs font-bold rounded-lg transition-all ${graphType === 'Ux' ? 'bg-violet-700 text-white' : 'bg-violet-50 text-violet-700 hover:bg-violet-100'}`}
                    >
                      U & x
                    </button>
                    <button 
                      onClick={() => setGraphType('Kv')}
                      className={`px-3 py-1.5 text-xs font-bold rounded-lg transition-all ${graphType === 'Kv' ? 'bg-pink-700 text-white' : 'bg-pink-50 text-pink-700 hover:bg-pink-100'}`}
                    >
                      K & v
                    </button>
                    <button 
                      onClick={() => setGraphType('UK')}
                      className={`px-3 py-1.5 text-xs font-bold rounded-lg transition-all ${graphType === 'UK' ? 'bg-slate-800 text-white' : 'bg-slate-100 text-slate-800 hover:bg-slate-200'}`}
                    >
                      U & K
                    </button>
                  </div>
                </div>
            </div>
              
            <div className="bg-slate-50 p-4 rounded-xl border border-slate-100 min-h-[300px]">
              {renderGraph()}
            </div>
          </section>

          </main>
        </div>

        {/* Footer Info */}
        <footer className="bg-white p-6 rounded-2xl shadow-sm border border-slate-200 text-center">
          <div className="flex items-center justify-center gap-2 text-slate-400 text-sm">
            <Zap size={16} />
            <span>Phát triển cho mục đích giáo dục Vật lý 11</span>
          </div>
        </footer>
      </div>
    </div>
  );
}
