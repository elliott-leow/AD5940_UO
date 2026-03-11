/*!
 *****************************************************************************
 @file:    AD5940Main.c
 @brief:   Urine output bioimpedance spectroscopy with inline RCAL.
 -----------------------------------------------------------------------------

Copyright (c) 2017-2019 Analog Devices, Inc. All Rights Reserved.

This software is proprietary to Analog Devices, Inc. and its licensors.
By using this software you agree to the terms of the associated
Analog Devices Software License Agreement.

*****************************************************************************/

/**
 * @addtogroup AD5940_System_Examples
 * @{
 *  @defgroup UrineOutput_Example
 *  @brief  4-electrode bioimpedance spectroscopy for urine output volume monitoring.
 *
 *  This example measures tissue bioimpedance using a 4-electrode (tetrapolar)
 *  configuration with frequency sweep (10 kHz - 100 kHz, 100 points logarithmic).
 *  Each frequency point includes an inline RCAL measurement for drift compensation.
 *
 *  Electrodes:
 *    CE0  = Excitation current drive (outer electrode 1)
 *    AIN1 = Current return via HSTIA  (outer electrode 2)
 *    AIN3 = Voltage sense positive    (inner electrode 1)
 *    AIN2 = Voltage sense negative    (inner electrode 2)
 *
 *  Serial Output Format (CSV, 230400 baud):
 *    URINE,<sweep_num>,<freq_hz>,<mag_ohm>,<phase_deg>
 *    SWEEP_DONE,<sweep_num>,<elapsed_ms>
 *
 *  @{
 */

#include "AD5940.h"
#include <stdio.h>
#include "string.h"
#include "math.h"
#include "UrineOutput.h"

#define APPBUFF_SIZE 512
uint32_t AppBuff[APPBUFF_SIZE];

/* Timestamp tracking */
static volatile uint32_t g_timestamp_ms = 0;
static uint32_t g_sweep_start_ms = 0;

/* Fast UART output - avoid printf %f which is extremely slow on Cortex-M3.
   Emit fixed-point integers instead: freq as int Hz, mag as x100, phase as x100. */
static void uart_putc(char c)
{
  extern int fputc(int c, FILE *f);
  fputc(c, 0);
}
static void uart_puts(const char *s)
{
  while(*s) uart_putc(*s++);
}
static void uart_putint(int32_t v)
{
  char buf[12];
  int i = 0;
  uint32_t u;
  if(v < 0) { uart_putc('-'); u = (uint32_t)(-v); } else { u = (uint32_t)v; }
  do { buf[i++] = '0' + (u % 10); u /= 10; } while(u);
  while(i--) uart_putc(buf[i]);
}
/* Print value as fixed-point with 2 decimal places: e.g. 12345 → "123.45" */
static void uart_putfix2(int32_t v)
{
  if(v < 0) { uart_putc('-'); v = -v; }
  uart_putint(v / 100);
  uart_putc('.');
  int frac = v % 100;
  uart_putc('0' + frac / 10);
  uart_putc('0' + frac % 10);
}

/* Show impedance result + debug diagnostics over UART */
static int32_t UrineShowResult(uint32_t *pData, uint32_t DataCount)
{
  float freq;
  fImpPol_Type *pImp = (fImpPol_Type*)pData;
  AppUrineCfg_Type *pCfg;

  AppUrineCtrl(URINECTRL_GETFREQ, &freq);
  AppUrineGetCfg(&pCfg);

  for(int i = 0; i < DataCount; i++)
  {
    int32_t freq_hz = (int32_t)(freq + 0.5f);
    int32_t mag_x100 = (int32_t)(pImp[i].Magnitude * 100.0f + 0.5f);
    int32_t phase_x100 = (int32_t)(pImp[i].Phase * (18000.0f / MATH_PI) + 0.5f);

    /* URINE,<sweep>,<freq_hz>,<mag>,<phase> */
    uart_puts("URINE,");
    uart_putint((int32_t)pCfg->SweepNum);
    uart_putc(',');
    uart_putint(freq_hz);
    uart_putc(',');
    uart_putfix2(mag_x100);
    uart_putc(',');
    uart_putfix2(phase_x100);
    uart_putc('\n');

    /* DBG,<fifo_cnt>,<residual>,<rcal_real>,<rcal_imag>,<rcal_mag_x100>,<resyncs>,<overflows>,<total_meas> */
    uart_puts("DBG,");
    uart_putint((int32_t)pCfg->Sync.last_fifo_count);
    uart_putc(',');
    uart_putint((int32_t)pCfg->Sync.last_residual);
    uart_putc(',');
    uart_putint(pCfg->Sync.last_rcal_real);
    uart_putc(',');
    uart_putint(pCfg->Sync.last_rcal_imag);
    uart_putc(',');
    uart_putfix2((int32_t)(pCfg->Sync.last_rcal_mag * 100.0f + 0.5f));
    uart_putc(',');
    uart_putint((int32_t)pCfg->Sync.total_resyncs);
    uart_putc(',');
    uart_putint((int32_t)pCfg->Sync.total_overflows);
    uart_putc(',');
    uart_putint((int32_t)pCfg->Sync.total_measurements);
    uart_putc('\n');

    /* DFT,<curr_r>,<curr_i>,<volt_r>,<volt_i>,<rtia_mag_x100>,<rtia_phase_x10000>,<sweep_idx> */
    uart_puts("DFT,");
    uart_putint(pCfg->Sync.last_curr_real);
    uart_putc(',');
    uart_putint(pCfg->Sync.last_curr_imag);
    uart_putc(',');
    uart_putint(pCfg->Sync.last_volt_real);
    uart_putc(',');
    uart_putint(pCfg->Sync.last_volt_imag);
    uart_putc(',');
    uart_putint((int32_t)(pCfg->Sync.last_rtia_mag * 100.0f + 0.5f));
    uart_putc(',');
    uart_putint((int32_t)(pCfg->Sync.last_rtia_phase * 10000.0f));
    uart_putc(',');
    uart_putint((int32_t)pCfg->Sync.last_sweep_index);
    uart_putc('\n');

    g_timestamp_ms += (uint32_t)(1000.0f / pCfg->UrineODR);
  }

  /* Check if sweep just completed.
     SweepIndex starts at 1 (pre-advanced during init) and returns to 1 after
     a full sweep. So SweepIndex==1 means the last point was just printed. */
  if(pCfg->SweepCfg.SweepEn == bTRUE && pCfg->SweepCfg.SweepIndex == 1)
  {
    uint32_t elapsed = g_timestamp_ms - g_sweep_start_ms;
    uart_puts("SWEEP_DONE,");
    uart_putint((int32_t)pCfg->SweepNum);
    uart_putc(',');
    uart_putint((int32_t)elapsed);
    uart_putc('\n');
    pCfg->SweepNum++;
    g_sweep_start_ms = g_timestamp_ms;
  }

  return 0;
}

/* Initialize AD5940 basic blocks */
static int32_t AD5940PlatformCfg(void)
{
  CLKCfg_Type clk_cfg;
  FIFOCfg_Type fifo_cfg;
  AGPIOCfg_Type gpio_cfg;

  AD5940_HWReset();
  AD5940_Initialize();

  /* Clock: 16MHz HFOSC */
  clk_cfg.ADCClkDiv = ADCCLKDIV_1;
  clk_cfg.ADCCLkSrc = ADCCLKSRC_HFOSC;
  clk_cfg.SysClkDiv = SYSCLKDIV_1;
  clk_cfg.SysClkSrc = SYSCLKSRC_HFOSC;
  clk_cfg.HfOSC32MHzMode = bFALSE;
  clk_cfg.HFOSCEn = bTRUE;
  clk_cfg.HFXTALEn = bFALSE;
  clk_cfg.LFOSCEn = bTRUE;
  AD5940_CLKCfg(&clk_cfg);

  /* FIFO: 4KB, DFT source, threshold=6 for 3 DFTs */
  fifo_cfg.FIFOEn = bFALSE;
  fifo_cfg.FIFOMode = FIFOMODE_FIFO;
  fifo_cfg.FIFOSize = FIFOSIZE_4KB;
  fifo_cfg.FIFOSrc = FIFOSRC_DFT;
  fifo_cfg.FIFOThresh = 6;  /* 3 DFT results x 2 words (Real + Imag) */
  AD5940_FIFOCfg(&fifo_cfg);
  fifo_cfg.FIFOEn = bTRUE;
  AD5940_FIFOCfg(&fifo_cfg);

  /* Interrupts */
  AD5940_INTCCfg(AFEINTC_1, AFEINTSRC_ALLINT, bTRUE);
  AD5940_INTCClrFlag(AFEINTSRC_ALLINT);
  AD5940_INTCCfg(AFEINTC_0, AFEINTSRC_DATAFIFOTHRESH, bTRUE);
  AD5940_INTCClrFlag(AFEINTSRC_ALLINT);

  /* GPIO */
  gpio_cfg.FuncSet = GP0_INT|GP1_SLEEP|GP2_SYNC;
  gpio_cfg.InputEnSet = 0;
  gpio_cfg.OutputEnSet = AGPIO_Pin0|AGPIO_Pin1|AGPIO_Pin2;
  gpio_cfg.OutVal = 0;
  gpio_cfg.PullEnSet = 0;
  AD5940_AGPIOCfg(&gpio_cfg);

  AD5940_SleepKeyCtrlS(SLPKEY_UNLOCK);
  return 0;
}

/* Configure all application parameters to match SensorPal settings */
static void AD5940UrineStructInit(void)
{
  AppUrineCfg_Type *pCfg;

  AppUrineGetCfg(&pCfg);

  /* Sequencer memory */
  pCfg->SeqStartAddr = 0;
  pCfg->MaxSeqLen = 512;

  /* Calibration resistor */
  pCfg->RcalVal = 10000.0;        /* 10kOhm RCAL */

  /* 4-wire electrode routing */
  pCfg->DswitchSel = SWD_CE0;     /* Excitation drive */
  pCfg->PswitchSel = SWP_CE0;
  pCfg->NswitchSel = SWN_AIN1;    /* Current return */
  pCfg->TswitchSel = SWT_AIN1;    /* Route through HSTIA */

  /* TIA: 1K RTIA, 32pF CTIA */
  pCfg->HstiaRtiaSel = HSTIARTIA_1K;
  pCfg->CtiaSel = 32;             /* 32pF - matching SensorPal */

  /* DAC: 600mVpp excitation */
  pCfg->ExcitBufGain = EXCITBUFGAIN_2;
  pCfg->HsDacGain = HSDACGAIN_1;
  pCfg->HsDacUpdateRate = 7;
  pCfg->DacVoltPP = 600.0;        /* 600mVpp - matching SensorPal */
  pCfg->BiasVolt = 0.0;

  /* ADC: PGA gain 1 */
  pCfg->AdcPgaGain = ADCPGA_1;
  pCfg->ADCSinc3Osr = ADCSINC3OSR_2;

  /* DFT: 2048 points, Hanning window - fast mode */
  pCfg->DftNum = DFTNUM_2048;
  pCfg->DftSrc = DFTSRC_SINC3;
  pCfg->HanWinEn = bTRUE;

  /* Power mode */
  pCfg->PwrMod = AFEPWR_LP;

  /* Sample rate per frequency point.
     Each 3-DFT measurement takes ~5-20ms depending on frequency.
     50 Hz = 20ms period gives safe margin for all frequencies.
     With 20 sweep points: 20 * 20ms = 400ms per sweep = ~2.5 sweeps/sec */
  pCfg->UrineODR = 50.0;
  pCfg->NumOfData = -1;           /* Continuous */

  /* FIFO threshold: 6 words for 3 DFTs */
  pCfg->FifoThresh = 6;

  /* Frequency sweep: 10 kHz to 100 kHz, 20 points, logarithmic - fast mode */
  pCfg->SweepCfg.SweepEn = bTRUE;
  pCfg->SweepCfg.SweepStart = 10000.0;   /* 10 kHz */
  pCfg->SweepCfg.SweepStop = 100000.0;   /* 100 kHz */
  pCfg->SweepCfg.SweepPoints = 20;
  pCfg->SweepCfg.SweepLog = bTRUE;       /* Logarithmic spacing */

  /* Fallback single frequency (if sweep disabled) */
  pCfg->SinFreq = 50000.0;
}

void AD5940_Main(void)
{
  uint32_t temp;

  /* Initialize AD5940 platform */
  AD5940PlatformCfg();

  /* Configure measurement parameters */
  AD5940UrineStructInit();

  /* Initialize measurement engine */
  printf("Initializing 4-wire BIS with inline RCAL...\n");
  AppUrineInit(AppBuff, APPBUFF_SIZE);
  AppUrineCtrl(URINECTRL_START, 0);

  /* Print CSV header */
  printf("# Urine Output Impedance Monitor - 4-Wire BIS with Inline RCAL\n");
  printf("# Sweep: 10 kHz - 100 kHz, 20 points, logarithmic\n");
  printf("# Excitation: 600 mVpp, RTIA: 1K, RCAL: 10K, DFT: 2048\n");
  printf("# 4-Electrode: CE0=Excite, AIN1=Current, AIN3-AIN2=Voltage\n");
  printf("# URINE,sweep,freq_hz,mag_ohm,phase_deg\n");
  printf("# DBG,fifo_cnt,residual,rcal_r,rcal_i,rcal_mag,resyncs,overflows,total_meas\n");
  printf("# DFT,curr_r,curr_i,volt_r,volt_i,rtia_mag_x100,rtia_phase_x10000,sweep_idx\n");

  /* Dump RTIA calibration table for offline reference */
  {
    AppUrineCfg_Type *pDumpCfg;
    AppUrineGetCfg(&pDumpCfg);

    /* Reconstruct sweep frequencies using the same algorithm as AD5940_SweepNext */
    float sweep_start = pDumpCfg->SweepCfg.SweepStart;
    float sweep_stop = pDumpCfg->SweepCfg.SweepStop;
    uint32_t sweep_points = pDumpCfg->SweepCfg.SweepPoints;

    for(uint32_t i = 0; i < sweep_points; i++)
    {
      float freq_i = sweep_start * pow(10.0f, (float)i * log10(sweep_stop / sweep_start) / (sweep_points - 1));
      int32_t freq_hz = (int32_t)(freq_i + 0.5f);

      uart_puts("RTIA_CAL,");
      uart_putint((int32_t)i);
      uart_putc(',');
      uart_putint(freq_hz);
      uart_putc(',');
      uart_putint((int32_t)(pDumpCfg->RtiaCalTable[i][0] * 100.0f + 0.5f));
      uart_putc(',');
      uart_putint((int32_t)(pDumpCfg->RtiaCalTable[i][1] * 10000.0f));
      uart_putc('\n');
    }
  }

  g_sweep_start_ms = 0;
  g_timestamp_ms = 0;

  /* Main measurement loop */
  while(1)
  {
    if(AD5940_GetMCUIntFlag())
    {
      AD5940_ClrMCUIntFlag();
      temp = APPBUFF_SIZE;
      AppUrineISR(AppBuff, &temp);
      UrineShowResult(AppBuff, temp);
    }
  }
}

/**
 * @}
 * @}
 */
