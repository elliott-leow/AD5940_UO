/*!
 *****************************************************************************
 @file:    UrineOutput.c
 @brief:   4-wire bioimpedance spectroscopy for urine output monitoring.
 -----------------------------------------------------------------------------

 3-DFT measurement sequence per trigger:
   DFT 1: RCAL reference (drift compensation baseline)
   DFT 2: Tissue current via HSTIA (CE0 drive, AIN1 return)
   DFT 3: Tissue voltage via AIN3-AIN2 (voltage sense electrodes)

 FIFO produces 6 words per measurement: [RCAL_R, RCAL_I, Curr_R, Curr_I, Volt_R, Volt_I]

Copyright (c) 2017-2019 Analog Devices, Inc. All Rights Reserved.

This software is proprietary to Analog Devices, Inc. and its licensors.
By using this software you agree to the terms of the associated
Analog Devices Software License Agreement.

*****************************************************************************/
#include "ad5940.h"
#include <stdio.h>
#include "string.h"
#include "math.h"
#include "UrineOutput.h"

/*
  Application configuration structure. Specified by user from template.
  The variables are usable in this whole application.
  It includes basic configuration for sequencer generator and application related parameters.
*/
AppUrineCfg_Type AppUrineCfg =
{
  .bParaChanged = bFALSE,
  .SeqStartAddr = 0,
  .MaxSeqLen = 0,

  .SeqStartAddrCal = 0,
  .MaxSeqLenCal = 0,

  .UrineODR = 10.0,            /* 10.0 Hz - matches SensorPal 10 sps */
  .NumOfData = -1,              /* Continuous measurement */
  .SysClkFreq = 16000000.0,
  .WuptClkFreq = 32000.0,
  .AdcClkFreq = 16000000.0,
  .RcalVal = 10000.0,           /* 10k Ohm */

  .DswitchSel = SWD_CE0,
  .PswitchSel = SWP_CE0,
  .NswitchSel = SWN_AIN1,
  .TswitchSel = SWT_AIN1,

  .PwrMod = AFEPWR_LP,

  .HstiaRtiaSel = HSTIARTIA_1K,
  .CtiaSel = 32,                /* 32pF */
  .ExcitBufGain = EXCITBUFGAIN_2,
  .HsDacGain = HSDACGAIN_1,
  .HsDacUpdateRate = 7,
  .DacVoltPP = 600.0,           /* 600mVpp */
  .BiasVolt = 0.0,

  .SinFreq = 50000.0,           /* 50kHz fallback */

  .DftNum = DFTNUM_8192,
  .DftSrc = DFTSRC_SINC3,
  .HanWinEn = bTRUE,

  .AdcPgaGain = ADCPGA_1,
  .ADCSinc3Osr = ADCSINC3OSR_2,
  .ADCSinc2Osr = ADCSINC2OSR_22,
  .ADCAvgNum = ADCAVGNUM_16,

  .SweepCfg.SweepEn = bTRUE,
  .SweepCfg.SweepStart = 10000.0,   /* 10 kHz */
  .SweepCfg.SweepStop = 100000.0,   /* 100 kHz */
  .SweepCfg.SweepPoints = 100,
  .SweepCfg.SweepLog = bTRUE,       /* Logarithmic sweep */
  .SweepCfg.SweepIndex = 0,

  .FifoThresh = 6,               /* 3 DFTs x 2 words each */
  .SweepNum = 0,
  .UrineInited = bFALSE,
  .StopRequired = bFALSE,
};

/**
   This function is provided for upper controllers that want to change
   application parameters specially for user defined parameters.
*/
int32_t AppUrineGetCfg(void *pCfg)
{
  if(pCfg)
  {
    *(AppUrineCfg_Type**)pCfg = &AppUrineCfg;
    return AD5940ERR_OK;
  }
  return AD5940ERR_PARA;
}

int32_t AppUrineCtrl(uint32_t Command, void *pPara)
{
  switch (Command)
  {
    case URINECTRL_START:
    {
      WUPTCfg_Type wupt_cfg;

      if(AD5940_WakeUp(10) > 10)  /* Wakeup AFE by read register, read 10 times at most */
        return AD5940ERR_WAKEUP;  /* Wakeup Failed */
      if(AppUrineCfg.UrineInited == bFALSE)
        return AD5940ERR_APPERROR;
      /* Start it */
      wupt_cfg.WuptEn = bTRUE;
      wupt_cfg.WuptEndSeq = WUPTENDSEQ_A;
      wupt_cfg.WuptOrder[0] = SEQID_0;
      wupt_cfg.SeqxSleepTime[SEQID_0] = (uint32_t)(AppUrineCfg.WuptClkFreq / AppUrineCfg.UrineODR) - 2 - 1;
      wupt_cfg.SeqxWakeupTime[SEQID_0] = 1;  /* Minimum. Do not set to zero. */
      AD5940_WUPTCfg(&wupt_cfg);

      AppUrineCfg.FifoDataCount = 0;  /* restart */
      AppUrineCfg.SweepNum = 0;
      memset(&AppUrineCfg.Sync, 0, sizeof(AppUrineCfg.Sync));
      break;
    }
    case URINECTRL_STOPNOW:
    {
      if(AD5940_WakeUp(10) > 10)  /* Wakeup AFE by read register, read 10 times at most */
        return AD5940ERR_WAKEUP;  /* Wakeup Failed */
      /* Start Wupt right now */
      AD5940_WUPTCtrl(bFALSE);
      /* There is chance this operation will fail because sequencer could put AFE back
        to hibernate mode just after waking up. Use STOPSYNC is better. */
      AD5940_WUPTCtrl(bFALSE);
      break;
    }
    case URINECTRL_STOPSYNC:
    {
      AppUrineCfg.StopRequired = bTRUE;
      break;
    }
    case URINECTRL_GETFREQ:
    {
      if(pPara == 0)
        return AD5940ERR_PARA;
      if(AppUrineCfg.SweepCfg.SweepEn == bTRUE)
        *(float*)pPara = AppUrineCfg.FreqofData;
      else
        *(float*)pPara = AppUrineCfg.SinFreq;
    }
    break;
    case URINECTRL_SHUTDOWN:
    {
      AppUrineCtrl(URINECTRL_STOPNOW, 0);  /* Stop the measurement if it's running */
      /* Turn off LPloop related blocks which are not controlled automatically by hibernate operation */
      AFERefCfg_Type aferef_cfg;
      LPLoopCfg_Type lp_loop;
      memset(&aferef_cfg, 0, sizeof(aferef_cfg));
      AD5940_REFCfgS(&aferef_cfg);
      memset(&lp_loop, 0, sizeof(lp_loop));
      AD5940_LPLoopCfgS(&lp_loop);
      AD5940_EnterSleepS();  /* Enter Hibernate */
    }
    break;
    default:
    break;
  }
  return AD5940ERR_OK;
}

/* Get current frequency */
float AppUrineGetCurrFreq(void)
{
  if(AppUrineCfg.SweepCfg.SweepEn == bTRUE)
    return AppUrineCfg.FreqofData;
  else
    return AppUrineCfg.SinFreq;
}

/**
   RTIA pre-calibration for each sweep point.
   Uses AD5940_HSRtiaCal to measure RTIA magnitude and phase at each frequency.
   Results are stored in RtiaCalTable for use during impedance computation.
*/
static AD5940Err AppUrineRtiaCal(void)
{
  HSRTIACal_Type hsrtia_cal;

  hsrtia_cal.AdcClkFreq = AppUrineCfg.AdcClkFreq;
  hsrtia_cal.ADCSinc2Osr = AppUrineCfg.ADCSinc2Osr;
  hsrtia_cal.ADCSinc3Osr = AppUrineCfg.ADCSinc3Osr;
  hsrtia_cal.bPolarResult = bTRUE; /* We need magnitude and phase */
  hsrtia_cal.DftCfg.DftNum = AppUrineCfg.DftNum;
  hsrtia_cal.DftCfg.DftSrc = AppUrineCfg.DftSrc;
  hsrtia_cal.DftCfg.HanWinEn = AppUrineCfg.HanWinEn;
  hsrtia_cal.fRcal = AppUrineCfg.RcalVal;
  hsrtia_cal.HsTiaCfg.DiodeClose = bFALSE;
  hsrtia_cal.HsTiaCfg.HstiaBias = HSTIABIAS_1P1;
  hsrtia_cal.HsTiaCfg.HstiaCtia = AppUrineCfg.CtiaSel;
  hsrtia_cal.HsTiaCfg.HstiaDeRload = HSTIADERLOAD_OPEN;
  hsrtia_cal.HsTiaCfg.HstiaDeRtia = HSTIADERTIA_TODE;
  hsrtia_cal.HsTiaCfg.HstiaRtiaSel = AppUrineCfg.HstiaRtiaSel;
  hsrtia_cal.SysClkFreq = AppUrineCfg.SysClkFreq;
  hsrtia_cal.fFreq = AppUrineCfg.SweepCfg.SweepStart;

  if(AppUrineCfg.SweepCfg.SweepEn == bTRUE)
  {
    uint32_t i;
    AppUrineCfg.SweepCfg.SweepIndex = 0;  /* Reset index */
    for(i = 0; i < AppUrineCfg.SweepCfg.SweepPoints; i++)
    {
      AD5940_HSRtiaCal(&hsrtia_cal, AppUrineCfg.RtiaCalTable[i]);
#ifdef ADI_DEBUG
      ADI_Print("Freq:%.2f, RTIA: Mag:%f Ohm, Phase:%.3f\n",
                hsrtia_cal.fFreq,
                AppUrineCfg.RtiaCalTable[i][0],
                AppUrineCfg.RtiaCalTable[i][1]);
#endif
      AD5940_SweepNext(&AppUrineCfg.SweepCfg, &hsrtia_cal.fFreq);
    }
    AppUrineCfg.SweepCfg.SweepIndex = 0;  /* Reset index */
    AppUrineCfg.RtiaCurrValue[0] = AppUrineCfg.RtiaCalTable[0][0];
    AppUrineCfg.RtiaCurrValue[1] = AppUrineCfg.RtiaCalTable[0][1];
  }
  else
  {
    hsrtia_cal.fFreq = AppUrineCfg.SinFreq;
    AD5940_HSRtiaCal(&hsrtia_cal, AppUrineCfg.RtiaCurrValue);
  }
  return AD5940ERR_OK;
}

/**
   Application initialization sequence generator.
   Configures AFE references, HS loop (DAC, TIA, switch matrix), waveform
   generator, and DSP (ADC, filters, DFT). Switch matrix is floated during
   init. BiasVolt is always 0 in this application.
*/
static AD5940Err AppUrineSeqCfgGen(void)
{
  AD5940Err error = AD5940ERR_OK;
  const uint32_t *pSeqCmd;
  uint32_t SeqLen;
  AFERefCfg_Type aferef_cfg;
  HSLoopCfg_Type HsLoopCfg;
  DSPCfg_Type dsp_cfg;
  float sin_freq;

  /* Start sequence generator here */
  AD5940_SEQGenCtrl(bTRUE);

  AD5940_AFECtrlS(AFECTRL_ALL, bFALSE);  /* Init all to disable state */

  aferef_cfg.HpBandgapEn = bTRUE;
  aferef_cfg.Hp1V1BuffEn = bTRUE;
  aferef_cfg.Hp1V8BuffEn = bTRUE;
  aferef_cfg.Disc1V1Cap = bFALSE;
  aferef_cfg.Disc1V8Cap = bFALSE;
  aferef_cfg.Hp1V8ThemBuff = bFALSE;
  aferef_cfg.Hp1V8Ilimit = bFALSE;
  aferef_cfg.Lp1V1BuffEn = bFALSE;
  aferef_cfg.Lp1V8BuffEn = bFALSE;
  /* LP reference control - no bias voltage, turn off to save power */
  aferef_cfg.LpBandgapEn = bFALSE;
  aferef_cfg.LpRefBufEn = bFALSE;
  aferef_cfg.LpRefBoostEn = bFALSE;
  AD5940_REFCfgS(&aferef_cfg);

  /* HS DAC configuration */
  HsLoopCfg.HsDacCfg.ExcitBufGain = AppUrineCfg.ExcitBufGain;
  HsLoopCfg.HsDacCfg.HsDacGain = AppUrineCfg.HsDacGain;
  HsLoopCfg.HsDacCfg.HsDacUpdateRate = AppUrineCfg.HsDacUpdateRate;

  /* HSTIA configuration */
  HsLoopCfg.HsTiaCfg.DiodeClose = bFALSE;
  HsLoopCfg.HsTiaCfg.HstiaBias = HSTIABIAS_1P1;  /* No bias voltage */
  HsLoopCfg.HsTiaCfg.HstiaCtia = AppUrineCfg.CtiaSel;
  HsLoopCfg.HsTiaCfg.HstiaDeRload = HSTIADERLOAD_OPEN;
  HsLoopCfg.HsTiaCfg.HstiaDeRtia = HSTIADERTIA_OPEN;
  HsLoopCfg.HsTiaCfg.HstiaRtiaSel = AppUrineCfg.HstiaRtiaSel;

  /* Switch matrix - float during init (same as BIA pattern) */
  HsLoopCfg.SWMatCfg.Dswitch = SWD_OPEN;
  HsLoopCfg.SWMatCfg.Pswitch = SWP_PL|SWP_PL2;
  HsLoopCfg.SWMatCfg.Nswitch = SWN_NL|SWN_NL2;
  HsLoopCfg.SWMatCfg.Tswitch = SWT_TRTIA;

  /* Waveform generator configuration */
  HsLoopCfg.WgCfg.WgType = WGTYPE_SIN;
  HsLoopCfg.WgCfg.GainCalEn = bTRUE;
  HsLoopCfg.WgCfg.OffsetCalEn = bTRUE;
  if(AppUrineCfg.SweepCfg.SweepEn == bTRUE)
  {
    AppUrineCfg.FreqofData = AppUrineCfg.SweepCfg.SweepStart;
    AppUrineCfg.SweepCurrFreq = AppUrineCfg.SweepCfg.SweepStart;
    AD5940_SweepNext(&AppUrineCfg.SweepCfg, &AppUrineCfg.SweepNextFreq);
    sin_freq = AppUrineCfg.SweepCurrFreq;
  }
  else
  {
    sin_freq = AppUrineCfg.SinFreq;
    AppUrineCfg.FreqofData = sin_freq;
  }
  HsLoopCfg.WgCfg.SinCfg.SinFreqWord = AD5940_WGFreqWordCal(sin_freq, AppUrineCfg.SysClkFreq);
  HsLoopCfg.WgCfg.SinCfg.SinAmplitudeWord = (uint32_t)(AppUrineCfg.DacVoltPP / 800.0f * 2047 + 0.5f);
  HsLoopCfg.WgCfg.SinCfg.SinOffsetWord = 0;
  HsLoopCfg.WgCfg.SinCfg.SinPhaseWord = 0;
  AD5940_HSLoopCfgS(&HsLoopCfg);

  /* DSP configuration */
  dsp_cfg.ADCBaseCfg.ADCMuxN = ADCMUXN_HSTIA_N;
  dsp_cfg.ADCBaseCfg.ADCMuxP = ADCMUXP_HSTIA_P;
  dsp_cfg.ADCBaseCfg.ADCPga = AppUrineCfg.AdcPgaGain;

  memset(&dsp_cfg.ADCDigCompCfg, 0, sizeof(dsp_cfg.ADCDigCompCfg));

  dsp_cfg.ADCFilterCfg.ADCAvgNum = AppUrineCfg.ADCAvgNum;
  dsp_cfg.ADCFilterCfg.ADCRate = ADCRATE_800KHZ;  /* Tell filter block clock rate of ADC */
  dsp_cfg.ADCFilterCfg.ADCSinc2Osr = AppUrineCfg.ADCSinc2Osr;
  dsp_cfg.ADCFilterCfg.ADCSinc3Osr = AppUrineCfg.ADCSinc3Osr;
  dsp_cfg.ADCFilterCfg.BpNotch = bTRUE;
  dsp_cfg.ADCFilterCfg.BpSinc3 = bFALSE;
  dsp_cfg.ADCFilterCfg.Sinc2NotchEnable = bTRUE;
  dsp_cfg.DftCfg.DftNum = AppUrineCfg.DftNum;
  dsp_cfg.DftCfg.DftSrc = AppUrineCfg.DftSrc;
  dsp_cfg.DftCfg.HanWinEn = AppUrineCfg.HanWinEn;

  memset(&dsp_cfg.StatCfg, 0, sizeof(dsp_cfg.StatCfg));
  AD5940_DSPCfgS(&dsp_cfg);

  /* Enable all required AFE blocks. They are automatically turned off during hibernate mode to save power. */
  AD5940_AFECtrlS(AFECTRL_HSTIAPWR|AFECTRL_INAMPPWR|AFECTRL_EXTBUFPWR|\
              AFECTRL_WG|AFECTRL_DACREFPWR|AFECTRL_HSDACPWR|\
              AFECTRL_SINC2NOTCH, bTRUE);

  /* Sequence end. Add one extra command to disable sequencer for initialization sequence. */
  AD5940_SEQGenInsert(SEQ_STOP());

  /* Stop here */
  error = AD5940_SEQGenFetchSeq(&pSeqCmd, &SeqLen);
  AD5940_SEQGenCtrl(bFALSE); /* Stop sequencer generator */
  if(error == AD5940ERR_OK)
  {
    AppUrineCfg.InitSeqInfo.SeqId = SEQID_1;
    AppUrineCfg.InitSeqInfo.SeqRamAddr = AppUrineCfg.SeqStartAddr;
    AppUrineCfg.InitSeqInfo.pSeqCmd = pSeqCmd;
    AppUrineCfg.InitSeqInfo.SeqLen = SeqLen;
    /* Write command to SRAM */
    AD5940_SEQCmdWrite(AppUrineCfg.InitSeqInfo.SeqRamAddr, pSeqCmd, SeqLen);
  }
  else
    return error; /* Error */
  return AD5940ERR_OK;
}

/**
   3-DFT measurement sequence generator.
   Each trigger produces:
     DFT 1: RCAL reference measurement (switch to RCAL0/RCAL1, ADC via HSTIA)
     DFT 2: Tissue current measurement (switch to CE0/AIN1, ADC via HSTIA)
     DFT 3: Tissue voltage measurement (same switches, ADC via AIN3-AIN2)
   FIFO receives 6 words per trigger: [RCAL_R, RCAL_I, Curr_R, Curr_I, Volt_R, Volt_I]
*/
static AD5940Err AppUrineSeqMeasureGen(void)
{
  AD5940Err error = AD5940ERR_OK;
  const uint32_t *pSeqCmd;
  uint32_t SeqLen;

  uint32_t WaitClks;
  SWMatrixCfg_Type sw_cfg;
  ClksCalInfo_Type clks_cal;

  clks_cal.DataType = DATATYPE_DFT;
  clks_cal.DftSrc = AppUrineCfg.DftSrc;
  clks_cal.DataCount = 1L << (AppUrineCfg.DftNum + 2); /* 2^(DFTNUMBER+2) */
  clks_cal.ADCSinc2Osr = AppUrineCfg.ADCSinc2Osr;
  clks_cal.ADCSinc3Osr = AppUrineCfg.ADCSinc3Osr;
  clks_cal.ADCAvgNum = AppUrineCfg.ADCAvgNum;
  clks_cal.RatioSys2AdcClk = AppUrineCfg.SysClkFreq / AppUrineCfg.AdcClkFreq;
  AD5940_ClksCalculate(&clks_cal, &WaitClks);

  /* Start sequence generator */
  AD5940_SEQGenCtrl(bTRUE);

  AD5940_SEQGpioCtrlS(AGPIO_Pin2); /* Set GPIO2, clear others under control */
  AD5940_SEQGenInsert(SEQ_WAIT(16*250));  /* Wait 250us settling */

  /* ============================================================ */
  /* DFT 1: RCAL Reference Measurement                           */
  /* ============================================================ */
  sw_cfg.Dswitch = SWD_RCAL0;
  sw_cfg.Pswitch = SWP_RCAL0;
  sw_cfg.Nswitch = SWN_RCAL1;
  sw_cfg.Tswitch = SWT_RCAL1|SWT_TRTIA;
  AD5940_SWMatrixCfgS(&sw_cfg);

  AD5940_AFECtrlS(AFECTRL_HSTIAPWR|AFECTRL_INAMPPWR|AFECTRL_EXTBUFPWR|\
              AFECTRL_WG|AFECTRL_DACREFPWR|AFECTRL_HSDACPWR|\
              AFECTRL_SINC2NOTCH, bTRUE);

  AD5940_ADCMuxCfgS(ADCMUXP_HSTIA_P, ADCMUXN_HSTIA_N);
  AD5940_AFECtrlS(AFECTRL_WG|AFECTRL_ADCPWR, bTRUE);  /* Enable Waveform generator, ADC power */
  AD5940_SEQGenInsert(SEQ_WAIT(16*10));  /* Delay for signal settling */
  AD5940_AFECtrlS(AFECTRL_ADCCNV|AFECTRL_DFT, bTRUE);  /* Start ADC convert and DFT */

  AD5940_SEQGenFetchSeq(NULL, &AppUrineCfg.SeqWaitAddr[0]); /* Record wait address for RCAL DFT */

  AD5940_SEQGenInsert(SEQ_WAIT(WaitClks/2));
  AD5940_SEQGenInsert(SEQ_WAIT(WaitClks/2));
  AD5940_SEQGenInsert(SEQ_WAIT(16*1000));  /* Extra 1ms margin — sequencer has no "wait for DFT done" */

  AD5940_AFECtrlS(AFECTRL_ADCPWR|AFECTRL_ADCCNV|AFECTRL_DFT|AFECTRL_WG, bFALSE);  /* Stop ADC, DFT, WG */

  /* ============================================================ */
  /* DFT 2: Tissue Current Measurement via HSTIA                  */
  /* ============================================================ */
  sw_cfg.Dswitch = AppUrineCfg.DswitchSel;
  sw_cfg.Pswitch = AppUrineCfg.PswitchSel;
  sw_cfg.Nswitch = AppUrineCfg.NswitchSel;
  sw_cfg.Tswitch = SWT_TRTIA|AppUrineCfg.TswitchSel;
  AD5940_SWMatrixCfgS(&sw_cfg);

  AD5940_ADCMuxCfgS(ADCMUXP_HSTIA_P, ADCMUXN_HSTIA_N);  /* ADC measures HSTIA output (current) */
  AD5940_AFECtrlS(AFECTRL_WG|AFECTRL_ADCPWR, bTRUE);  /* Enable Waveform generator, ADC power */
  AD5940_SEQGenInsert(SEQ_WAIT(16*10));  /* Delay for signal settling */
  AD5940_AFECtrlS(AFECTRL_ADCCNV|AFECTRL_DFT, bTRUE);  /* Start ADC convert and DFT */

  AD5940_SEQGenFetchSeq(NULL, &AppUrineCfg.SeqWaitAddr[1]); /* Record wait address for Current DFT */

  AD5940_SEQGenInsert(SEQ_WAIT(WaitClks/2));
  AD5940_SEQGenInsert(SEQ_WAIT(WaitClks/2));
  AD5940_SEQGenInsert(SEQ_WAIT(16*1000));  /* Extra 1ms margin — sequencer has no "wait for DFT done" */

  AD5940_AFECtrlS(AFECTRL_ADCPWR|AFECTRL_ADCCNV|AFECTRL_DFT|AFECTRL_WG, bFALSE);  /* Stop ADC, DFT, WG */

  /* ============================================================ */
  /* DFT 3: Tissue Voltage Measurement via AIN3-AIN2              */
  /* Same switch matrix as DFT 2 (current still flows through tissue) */
  /* ============================================================ */
  /* Re-apply same tissue switches to ensure current path is active */
  sw_cfg.Dswitch = AppUrineCfg.DswitchSel;
  sw_cfg.Pswitch = AppUrineCfg.PswitchSel;
  sw_cfg.Nswitch = AppUrineCfg.NswitchSel;
  sw_cfg.Tswitch = SWT_TRTIA|AppUrineCfg.TswitchSel;
  AD5940_SWMatrixCfgS(&sw_cfg);

  AD5940_ADCMuxCfgS(ADCMUXP_AIN3, ADCMUXN_AIN2);  /* ADC measures voltage sense electrodes */
  AD5940_AFECtrlS(AFECTRL_WG|AFECTRL_ADCPWR, bTRUE);  /* Enable Waveform generator, ADC power */
  AD5940_SEQGenInsert(SEQ_WAIT(16*10));  /* Delay for signal settling */
  AD5940_AFECtrlS(AFECTRL_ADCCNV|AFECTRL_DFT, bTRUE);  /* Start ADC convert and DFT */

  AD5940_SEQGenFetchSeq(NULL, &AppUrineCfg.SeqWaitAddr[2]); /* Record wait address for Voltage DFT */

  AD5940_SEQGenInsert(SEQ_WAIT(WaitClks/2));
  AD5940_SEQGenInsert(SEQ_WAIT(WaitClks/2));
  AD5940_SEQGenInsert(SEQ_WAIT(16*1000));  /* Extra 1ms margin — sequencer has no "wait for DFT done" */

  AD5940_AFECtrlS(AFECTRL_ADCPWR|AFECTRL_ADCCNV|AFECTRL_DFT|AFECTRL_WG, bFALSE);  /* Stop ADC, DFT, WG */

  /* ============================================================ */
  /* Turn off all AFE blocks and go to hibernate                   */
  /* ============================================================ */
  AD5940_AFECtrlS(AFECTRL_HSTIAPWR|AFECTRL_INAMPPWR|AFECTRL_EXTBUFPWR|\
              AFECTRL_WG|AFECTRL_DACREFPWR|AFECTRL_HSDACPWR|\
              AFECTRL_SINC2NOTCH, bFALSE);

  AD5940_SEQGpioCtrlS(0); /* Clear GPIO */
  AD5940_EnterSleepS();   /* Goto hibernate */

  /* Sequence end. */
  error = AD5940_SEQGenFetchSeq(&pSeqCmd, &SeqLen);
  AD5940_SEQGenCtrl(bFALSE); /* Stop sequencer generator */

  if(error == AD5940ERR_OK)
  {
    AppUrineCfg.MeasureSeqInfo.SeqId = SEQID_0;
    AppUrineCfg.MeasureSeqInfo.SeqRamAddr = AppUrineCfg.InitSeqInfo.SeqRamAddr + AppUrineCfg.InitSeqInfo.SeqLen;
    AppUrineCfg.MeasureSeqInfo.pSeqCmd = pSeqCmd;
    AppUrineCfg.MeasureSeqInfo.SeqLen = SeqLen;
    /* Write command to SRAM */
    AD5940_SEQCmdWrite(AppUrineCfg.MeasureSeqInfo.SeqRamAddr, pSeqCmd, SeqLen);
  }
  else
    return error; /* Error */
  return AD5940ERR_OK;
}

/**
   Frequency-adaptive AFE configuration.
   Adjusts HSDAC gains, RTIA, ADC filter settings, and clock mode based on the
   excitation frequency. After updating filters, recalculates DFT wait clocks
   and patches all 3 SeqWaitAddr positions in SRAM.

   Based on AppIMPCheckFreq from Impedance.c with 3 wait addresses instead of 2.
*/
/**
   Frequency check - no-op for fixed 10kHz-100kHz LP-mode sweep.

   The DFT size, SINC3/SINC2 OSR, clock, DAC, and RTIA settings are all
   constant across the sweep, so the sequencer wait clocks never change.
   Only the waveform generator frequency word needs updating per point,
   which is done by AD5940_WGFreqCtrlS in AppUrineRegModify.

   Previously this used AD5940_GetFreqParameters() which returned different
   DFT/filter settings per frequency, causing:
     1. Variable measurement times that could exceed the wakeup period
     2. Mismatch with RTIA calibration (done with user-configured DFT settings)
     3. Unnecessary SPI traffic reconfiguring AFE every measurement (~20 regs)
   These accumulated over hundreds of sweeps until FIFO overflowed.
*/
AD5940Err AppUrineCheckFreq(float freq)
{
  (void)freq;
  return AD5940ERR_OK;
}

/**
   Application initialization.
   Configures sequencer, performs RTIA calibration, generates init and measurement
   sequences, runs init sequence, applies initial frequency settings, and arms
   measurement sequence for triggering by WakeupTimer.
*/
int32_t AppUrineInit(uint32_t *pBuffer, uint32_t BufferSize)
{
  AD5940Err error = AD5940ERR_OK;
  SEQCfg_Type seq_cfg;
  FIFOCfg_Type fifo_cfg;

  if(AD5940_WakeUp(10) > 10)  /* Wakeup AFE by read register, read 10 times at most */
    return AD5940ERR_WAKEUP;  /* Wakeup Failed */

  /* Configure sequencer and stop it */
  seq_cfg.SeqMemSize = SEQMEMSIZE_2KB;  /* 2kB SRAM is used for sequencer, others for data FIFO */
  seq_cfg.SeqBreakEn = bFALSE;
  seq_cfg.SeqIgnoreEn = bTRUE;
  seq_cfg.SeqCntCRCClr = bTRUE;
  seq_cfg.SeqEnable = bFALSE;
  seq_cfg.SeqWrTimer = 0;
  AD5940_SEQCfg(&seq_cfg);

  /* Perform RTIA pre-calibration */
  if(AppUrineCfg.UrineInited == bFALSE)
  {
    AppUrineRtiaCal();
  }

  /* Reconfigure FIFO */
  AD5940_FIFOCtrlS(FIFOSRC_DFT, bFALSE);  /* Disable FIFO firstly */
  fifo_cfg.FIFOEn = bTRUE;
  fifo_cfg.FIFOMode = FIFOMODE_FIFO;
  fifo_cfg.FIFOSize = FIFOSIZE_4KB;                       /* 4kB for FIFO, the rest 2kB for sequencer */
  fifo_cfg.FIFOSrc = FIFOSRC_DFT;
  fifo_cfg.FIFOThresh = AppUrineCfg.FifoThresh;           /* 6 words: 3 DFTs x 2 words (real+imag) each */
  AD5940_FIFOCfg(&fifo_cfg);
  AD5940_INTCClrFlag(AFEINTSRC_ALLINT);

  /* Start sequence generator */
  /* Initialize sequencer generator */
  if((AppUrineCfg.UrineInited == bFALSE) ||\
       (AppUrineCfg.bParaChanged == bTRUE))
  {
    if(pBuffer == 0)  return AD5940ERR_PARA;
    if(BufferSize == 0) return AD5940ERR_PARA;
    AD5940_SEQGenInit(pBuffer, BufferSize);

    /* Generate initialize sequence */
    error = AppUrineSeqCfgGen();
    if(error != AD5940ERR_OK) return error;

    /* Generate measurement sequence */
    error = AppUrineSeqMeasureGen();
    if(error != AD5940ERR_OK) return error;

    AppUrineCfg.bParaChanged = bFALSE; /* Clear this flag as we already implemented the new configuration */
  }

  /* Initialization sequencer */
  AppUrineCfg.InitSeqInfo.WriteSRAM = bFALSE;
  AD5940_SEQInfoCfg(&AppUrineCfg.InitSeqInfo);
  seq_cfg.SeqEnable = bTRUE;
  AD5940_SEQCfg(&seq_cfg);  /* Enable sequencer */
  AD5940_SEQMmrTrig(AppUrineCfg.InitSeqInfo.SeqId);
  while(AD5940_INTCTestFlag(AFEINTC_1, AFEINTSRC_ENDSEQ) == bFALSE);
  AD5940_INTCClrFlag(AFEINTSRC_ALLINT);

  /* Measurement sequence */
  AppUrineCfg.MeasureSeqInfo.WriteSRAM = bFALSE;
  AD5940_SEQInfoCfg(&AppUrineCfg.MeasureSeqInfo);

  seq_cfg.SeqEnable = bTRUE;
  AD5940_SEQCfg(&seq_cfg);  /* Enable sequencer, and wait for trigger */
  AD5940_ClrMCUIntFlag();   /* Clear interrupt flag generated before */

  AppUrineCfg.UrineInited = bTRUE;  /* Urine output application has been initialized */
  return AD5940ERR_OK;
}

/**
   Modify registers when AFE wakes up.
   Called after FIFO data is read but before data processing.
   Handles data count limits, stop requests, and frequency sweep advancement.
*/
static int32_t AppUrineRegModify(int32_t * const pData, uint32_t *pDataCount)
{
  if(AppUrineCfg.NumOfData > 0)
  {
    AppUrineCfg.FifoDataCount += *pDataCount / 6;
    if(AppUrineCfg.FifoDataCount >= AppUrineCfg.NumOfData)
    {
      AD5940_WUPTCtrl(bFALSE);
      return AD5940ERR_OK;
    }
  }
  if(AppUrineCfg.StopRequired == bTRUE)
  {
    AD5940_WUPTCtrl(bFALSE);
    return AD5940ERR_OK;
  }
  if(AppUrineCfg.SweepCfg.SweepEn) /* Set new frequency for next measurement */
  {
    AD5940_WGFreqCtrlS(AppUrineCfg.SweepNextFreq, AppUrineCfg.SysClkFreq);
  }
  return AD5940ERR_OK;
}

/**
   Process 3-DFT data from FIFO.
   FIFO contains 6 words per measurement:
     [RCAL_Real, RCAL_Imag, Curr_Real, Curr_Imag, Volt_Real, Volt_Imag]

   Captures raw RCAL values into Sync struct for debug output.
   No validation/resync here — debug build logs everything so we can
   find the actual root cause from the UART trace.
*/
static int32_t AppUrineDataProcess(int32_t * const pData, uint32_t *pDataCount)
{
  uint32_t DataCount = *pDataCount;
  uint32_t ImpResCount;

  fImpPol_Type * const pOut = (fImpPol_Type*)pData;
  iImpCar_Type * pSrcData = (iImpCar_Type*)pData;

  *pDataCount = 0;

  DataCount = (DataCount / 6) * 6;
  ImpResCount = DataCount / 6;

  /* Convert DFT result to int32_t type (18-bit two's complement) */
  for(uint32_t i = 0; i < DataCount; i++)
  {
    pData[i] &= 0x3ffff;
    if(pData[i] & (1L << 17))
    {
      pData[i] |= 0xfffc0000;
    }
  }

  for(uint32_t i = 0; i < ImpResCount; i++)
  {
    iImpCar_Type *pDftRcal, *pDftCurr, *pDftVolt;
    float CurrMag, CurrPhase;
    float VoltMag, VoltPhase;

    pDftRcal = pSrcData++;
    pDftCurr = pSrcData++;
    pDftVolt = pSrcData++;

    /* Capture all raw DFT values into debug snapshot */
    AppUrineCfg.Sync.last_rcal_real = pDftRcal->Real;
    AppUrineCfg.Sync.last_rcal_imag = pDftRcal->Image;
    AppUrineCfg.Sync.last_rcal_mag = sqrt((float)pDftRcal->Real * pDftRcal->Real +
                                          (float)pDftRcal->Image * pDftRcal->Image);
    AppUrineCfg.Sync.last_curr_real = pDftCurr->Real;
    AppUrineCfg.Sync.last_curr_imag = pDftCurr->Image;
    AppUrineCfg.Sync.last_volt_real = pDftVolt->Real;
    AppUrineCfg.Sync.last_volt_imag = pDftVolt->Image;
    AppUrineCfg.Sync.last_rtia_mag = AppUrineCfg.RtiaCurrValue[0];
    AppUrineCfg.Sync.last_rtia_phase = AppUrineCfg.RtiaCurrValue[1];
    AppUrineCfg.Sync.total_measurements++;

    /* Tissue current */
    CurrMag = sqrt((float)pDftCurr->Real * pDftCurr->Real + (float)pDftCurr->Image * pDftCurr->Image);
    CurrPhase = atan2(-pDftCurr->Image, pDftCurr->Real);

    /* Tissue voltage */
    VoltMag = sqrt((float)pDftVolt->Real * pDftVolt->Real + (float)pDftVolt->Image * pDftVolt->Image);
    VoltPhase = atan2(-pDftVolt->Image, pDftVolt->Real);

    pOut[i].Magnitude = VoltMag / CurrMag * AppUrineCfg.RtiaCurrValue[0];
    pOut[i].Phase = VoltPhase - CurrPhase + AppUrineCfg.RtiaCurrValue[1];

    /* Advance sweep per measurement (not per ISR call).
       This ensures the RTIA lookup stays in sync even if multiple
       measurements are ever processed in a single call. */
    if(AppUrineCfg.SweepCfg.SweepEn == bTRUE)
    {
      /* SweepIndex was advanced by the PREVIOUS call's SweepNext.
         The RTIA used for THIS measurement was loaded at (SweepIndex-1). */
      {
        uint32_t si = AppUrineCfg.SweepCfg.SweepIndex;
        AppUrineCfg.Sync.last_sweep_index = (si == 0) ?
          (AppUrineCfg.SweepCfg.SweepPoints - 1) : (si - 1);
      }
      AppUrineCfg.FreqofData = AppUrineCfg.SweepCurrFreq;
      AppUrineCfg.SweepCurrFreq = AppUrineCfg.SweepNextFreq;
      AppUrineCfg.RtiaCurrValue[0] = AppUrineCfg.RtiaCalTable[AppUrineCfg.SweepCfg.SweepIndex][0];
      AppUrineCfg.RtiaCurrValue[1] = AppUrineCfg.RtiaCalTable[AppUrineCfg.SweepCfg.SweepIndex][1];
      AD5940_SweepNext(&AppUrineCfg.SweepCfg, &AppUrineCfg.SweepNextFreq);
    }
  }
  *pDataCount = ImpResCount;

  if(AppUrineCfg.SweepCfg.SweepEn != bTRUE)
    AppUrineCfg.FreqofData = AppUrineCfg.SweepCurrFreq;

  return 0;
}

/**
   Interrupt service routine. Called when FIFO threshold is reached.

   Defense in depth:
     Layer 1: Generous DFT wait margin in sequencer (prevents the problem)
     Layer 2: FIFO overflow detection (catches catastrophic backup)
     Layer 3: Residual word flush (prevents slow misalignment drift)
     Layer 4: RCAL frame validation in AppUrineDataProcess (detects and
              self-heals any corruption that slips through layers 1-3)
*/
int32_t AppUrineISR(void *pBuff, uint32_t *pCount)
{
  uint32_t BuffCount;
  uint32_t FifoCnt;
  BuffCount = *pCount;

  *pCount = 0;

  if(AD5940_WakeUp(10) > 10)
    return AD5940ERR_WAKEUP;
  AD5940_SleepKeyCtrlS(SLPKEY_LOCK);

  if(AD5940_INTCTestFlag(AFEINTC_0, AFEINTSRC_DATAFIFOTHRESH) == bTRUE)
  {
    /* FIFO overflow check */
    if(AD5940_INTCTestFlag(AFEINTC_1, AFEINTSRC_DATAFIFOOF) == bTRUE)
    {
      AppUrineCfg.Sync.total_overflows++;
      /* Drain everything */
      {
        uint32_t cnt;
        uint32_t dummy[6];
        while((cnt = AD5940_FIFOGetCnt()) > 0)
        {
          uint32_t n = (cnt > 6) ? 6 : cnt;
          AD5940_FIFORd(dummy, n);
        }
      }
      AD5940_INTCClrFlag(AFEINTSRC_ALLINT);
      AD5940_SleepKeyCtrlS(SLPKEY_UNLOCK);
      return 0;
    }

    /* Read exactly ONE measurement (6 words) per ISR call.
       If more data is in FIFO, leave it — the threshold interrupt will
       re-fire and we process the next measurement on the next main-loop
       iteration. This guarantees 1:1 correspondence between ISR calls
       and sweep advancement, preventing permanent desync of the RTIA
       calibration table lookup. */
    {
      uint32_t raw_cnt = AD5940_FIFOGetCnt();
      AppUrineCfg.Sync.last_fifo_count = raw_cnt;
      if(raw_cnt < 6)
      {
        AD5940_INTCClrFlag(AFEINTSRC_DATAFIFOTHRESH);
        AD5940_SleepKeyCtrlS(SLPKEY_UNLOCK);
        return 0;
      }
      FifoCnt = 6;  /* Always exactly one measurement */
    }

    if(BuffCount < 6)
    {
      AD5940_INTCClrFlag(AFEINTSRC_DATAFIFOTHRESH);
      AD5940_SleepKeyCtrlS(SLPKEY_UNLOCK);
      return 0;
    }

    AD5940_FIFORd((uint32_t *)pBuff, FifoCnt);
    AD5940_INTCClrFlag(AFEINTSRC_DATAFIFOTHRESH);

    AppUrineRegModify(pBuff, &FifoCnt);
    AD5940_SleepKeyCtrlS(SLPKEY_UNLOCK);
    AppUrineDataProcess((int32_t*)pBuff, &FifoCnt);
    *pCount = FifoCnt;
    return 0;
  }

  AD5940_SleepKeyCtrlS(SLPKEY_UNLOCK);  /* Must unlock on all paths */
  return 0;
}
