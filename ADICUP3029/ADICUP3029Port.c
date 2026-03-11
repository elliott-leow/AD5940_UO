/*!
 *****************************************************************************
 @file:    ADICUP3029Port.c
 @author:  Neo Xu
 @brief:   The port for ADI's ADICUP3029 board.
 -----------------------------------------------------------------------------

Copyright (c) 2017-2019 Analog Devices, Inc. All Rights Reserved.

This software is proprietary to Analog Devices, Inc. and its licensors.
By using this software you agree to the terms of the associated
Analog Devices Software License Agreement.

*****************************************************************************/

#include <AD5940.h>
#include "ADuCM3029.h"

#define SYSTICK_MAXCOUNT ((1L<<24)-1)
#define SYSTICK_CLKFREQ   26000000L
volatile static uint32_t ucInterrupted = 0;

void AD5940_ReadWriteNBytes(unsigned char *pSendBuffer, unsigned char *pRecvBuff, unsigned long length)
{
  uint32_t tx_count = 0, rx_count = 0;
  pADI_SPI0->CNT = length;
  while(1) {
    uint32_t fifo_sta = pADI_SPI0->FIFO_STAT;
    if(rx_count < length) {
      if(fifo_sta & 0xf00) {
        *pRecvBuff++ = pADI_SPI0->RX;
        rx_count++;
      }
    }
    if(tx_count < length) {
      if((fifo_sta & 0xf) < 8) {
        pADI_SPI0->TX = *pSendBuffer++;
        tx_count++;
      }
    }
    if(rx_count == length && tx_count == length)
      break;
  }
  while((pADI_SPI0->STAT & BITM_SPI_STAT_XFRDONE) == 0);
}

void AD5940_CsClr(void)
{
  pADI_GPIO1->CLR = (1 << 10);
}

void AD5940_CsSet(void)
{
  pADI_GPIO1->SET = (1 << 10);
}

void AD5940_RstSet(void)
{
  pADI_GPIO2->SET = 1 << 6;
}

void AD5940_RstClr(void)
{
  pADI_GPIO2->CLR = 1 << 6;
}

void AD5940_Delay10us(uint32_t time)
{
  if(time == 0) return;
  if(time * 10 < SYSTICK_MAXCOUNT / (SYSTICK_CLKFREQ / 1000000)) {
    SysTick->LOAD = time * 10 * (SYSTICK_CLKFREQ / 1000000);
    SysTick->CTRL = (1 << 2) | (1 << 0);
    while(!((SysTick->CTRL) & (1 << 16)));
    SysTick->CTRL = 0;
  } else {
    AD5940_Delay10us(time / 2);
    AD5940_Delay10us(time / 2 + (time & 1));
  }
}

uint32_t AD5940_GetMCUIntFlag(void)
{
  return ucInterrupted;
}

uint32_t AD5940_ClrMCUIntFlag(void)
{
  pADI_XINT0->CLR = BITM_XINT_CLR_IRQ0;
  ucInterrupted = 0;
  return 1;
}

uint32_t AD5940_MCUResourceInit(void *pCfg)
{
  /* Step1: Initialize SPI peripheral and GPIOs for CS/RST */
  pADI_GPIO0->PE = 0xFFFF;
  pADI_GPIO1->PE = 0xFFFF;
  pADI_GPIO2->PE = 0xFFFF;
  pADI_GPIO2->OEN |= (1 << 6);    /* P2.6 = AD5940 Reset */
  pADI_GPIO2->SET = 1 << 6;

  /* SPI pins: P0.0=SCLK, P0.1=MOSI, P0.2=MISO, P1.10=CS */
  pADI_GPIO0->CFG = (1<<0)|(1<<2)|(1<<4)|(pADI_GPIO0->CFG & (~((3<<0)|(3<<2)|(3<<4))));
  pADI_GPIO1->CFG &= ~(3 << 14);  /* P1.10 GPIO function */
  pADI_GPIO1->OEN |= (1 << 10);   /* P1.10 Output Enable */

  /* SPI configuration */
  pADI_SPI0->DIV = 0;             /* 13MHz baudrate */
  pADI_SPI0->CTL = BITM_SPI_CTL_CSRST |
      BITM_SPI_CTL_MASEN |
      BITM_SPI_CTL_OEN |
      BITM_SPI_CTL_RXOF |
      BITM_SPI_CTL_TIM |
      BITM_SPI_CTL_SPIEN;
  pADI_SPI0->CNT = 1;

  /* Step2: GPIO interrupt for AD5940 INT output (P0.15, falling edge) */
  pADI_GPIO0->IEN |= 1 << 15;
  pADI_XINT0->CFG0 = (0x1 << 0) | (1 << 3);
  pADI_XINT0->CLR = BITM_XINT_CLR_IRQ0;
  NVIC_EnableIRQ(XINT_EVT0_IRQn);

  AD5940_CsSet();
  AD5940_RstSet();
  return 0;
}

/* AD5940 interrupt handler */
void Ext_Int0_Handler()
{
  pADI_XINT0->CLR = BITM_XINT_CLR_IRQ0;
  ucInterrupted = 1;
}
