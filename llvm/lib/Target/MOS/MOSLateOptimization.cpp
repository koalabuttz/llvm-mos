//===-- MOSLateOptimization.cpp - MOS Late Optimization -------------------===//
//
// Part of LLVM-MOS, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the MOS late optimization pass.
//
// This pass performs simple optimizations once pseudo-instructions have been
// fully lowered. These optimizations might otherwise increase register pressure
// and cause spills, so they're done opportunistically at the very end.
//
//===----------------------------------------------------------------------===//

#include "MOSLateOptimization.h"

#include "MCTargetDesc/MOSMCTargetDesc.h"
#include "MOS.h"
#include "MOSInstrBuilder.h"
#include "MOSRegisterInfo.h"
#include "MOSSubtarget.h"

#include "llvm/ADT/SmallSet.h"
#include "llvm/CodeGen/GlobalISel/MachineIRBuilder.h"
#include "llvm/CodeGen/LivePhysRegs.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"

#define DEBUG_TYPE "mos-late-opt"

using namespace llvm;

namespace {

class MOSLateOptimization : public MachineFunctionPass {
public:
  static char ID;

  MOSLateOptimization() : MachineFunctionPass(ID) {
    llvm::initializeMOSLateOptimizationPass(*PassRegistry::getPassRegistry());
  }

  bool runOnMachineFunction(MachineFunction &MF) override;
  bool lowerCmpZeros(MachineBasicBlock &MBB) const;
  void lowerCmpZero(MachineInstr &MI) const;
  bool combineLdImm(MachineBasicBlock &MBB) const;
  bool tailJMP(MachineBasicBlock &MBB) const;
  bool eliminateRedundantCompares(MachineFunction &MF) const;
  bool foldConstantCarryBranch(MachineBasicBlock &MBB) const;
};

bool MOSLateOptimization::runOnMachineFunction(MachineFunction &MF) {
  bool Changed = false;
  for (MachineBasicBlock &MBB : MF) {
    Changed |= lowerCmpZeros(MBB);
    Changed |= combineLdImm(MBB);
    Changed |= tailJMP(MBB);
    Changed |= foldConstantCarryBranch(MBB);
  }
  // Run after per-block passes since this crosses block boundaries.
  Changed |= eliminateRedundantCompares(MF);
  return Changed;
}

static bool definesNZ(const MachineInstr &MI, Register Val, const MOSSubtarget &STI) {
  if (MI.getOpcode() == MOS::CL)
    return false;
  if (STI.hasSPC700() && MI.getOpcode() == MOS::PL)
    return false;
  if (MI.getOpcode() == MOS::MOVImag8)
    return false;
  if (MI.getOpcode() == MOS::STImag8)
    return false;
  if (MI.definesRegister(Val, /*TRI=*/nullptr))
    return true;
  switch (MI.getOpcode()) {
  default:
    return false;
  case MOS::TA:
  case MOS::T_A:
  case MOS::TX:
  case MOS::LDImag8:
    return MI.getOperand(1).getReg() == Val;
  }
}

bool MOSLateOptimization::lowerCmpZeros(MachineBasicBlock &MBB) const {
  const auto &MRI = MBB.getParent()->getRegInfo();
  const auto &STI = MBB.getParent()->getSubtarget<MOSSubtarget>();
  const auto *TRI = MRI.getTargetRegisterInfo();
  bool Changed = false;
  for (MachineInstr &MI : make_early_inc_range(mbb_reverse(MBB))) {
    if (MI.getOpcode() != MOS::CmpZero)
      continue;

    if (MI.allDefsAreDead()) {
      MI.eraseFromParent();
      continue;
    }

    Register Val = MI.getOperand(0).getReg();

    for (auto &J : mbb_reverse(MBB.begin(), MI)) {
      if (J.isDebugInstr())
        continue;
      if (J.isCall() || J.isInlineAsm())
        break;
      if (definesNZ(J, Val, STI)) {
        Changed = true;
        J.addOperand(MachineOperand::CreateReg(MOS::NZ, /*isDef=*/true,
                                               /*isImp=*/true));
        MI.eraseFromParent();
        break;
      }
      if (J.modifiesRegister(MOS::NZ, TRI))
        break;
      bool ClobbersNZ = true;
      if (J.isBranch() || (J.mayStore() && !J.mayLoad()))
        ClobbersNZ = false;
      else
        switch (J.getOpcode()) {
        case MOS::CL:
        case MOS::CLV:
        case MOS::LDCImm:
        case MOS::MOVImag8:
        case MOS::STImag8:
        case MOS::PH:
        case MOS::SWAP:
          ClobbersNZ = false;
          break;
        case MOS::PL:
          if (STI.hasSPC700())
            ClobbersNZ = false;
          break;
        }
      if (ClobbersNZ)
        break;
    }
    if (Changed)
      continue;

    Changed = true;
    lowerCmpZero(MI);
  }
  return Changed;
}

void MOSLateOptimization::lowerCmpZero(MachineInstr &MI) const {
  auto &MBB = *MI.getParent();
  const auto &MRI = MBB.getParent()->getRegInfo();
  const auto *TRI = MRI.getTargetRegisterInfo();
  const MOSSubtarget &STI = MBB.getParent()->getSubtarget<MOSSubtarget>();
  Register Val = MI.getOperand(0).getReg();

  LivePhysRegs PhysRegs;
  PhysRegs.init(*TRI);
  PhysRegs.addLiveOuts(MBB);
  for (auto &J :
       make_range(MBB.rbegin(), MachineBasicBlock::reverse_iterator(MI)))
    PhysRegs.stepBackward(J);

  MachineIRBuilder Builder(MI);
  switch (Val) {
  default: {
    assert(MOS::Imag8RegClass.contains(Val));
    Register Tmp = 0;
    if (PhysRegs.available(MRI, MOS::A))
      Tmp = MOS::A;
    else if (PhysRegs.available(MRI, MOS::X))
      Tmp = MOS::X;
    else if (PhysRegs.available(MRI, MOS::Y))
      Tmp = MOS::Y;
    MachineInstrBuilder Access;
    if (Tmp) {
      Access = Builder.buildInstr(MOS::LDImag8, {Tmp}, {Val});
    } else {
      SmallSet<Register, 3> Defined;

      // At this point, unless we can find a GPR with the value, it'll take 4
      // bytes and 10 cycles for an INC ZP DEC ZP. So look really hard for the
      // value in a GPR.
      for (auto &J : mbb_reverse(MBB.begin(), MI)) {
        if (J.getOpcode() == MOS::LDImag8 && J.getOperand(1).getReg() == Val &&
            !Defined.contains(J.getOperand(0).getReg())) {
          Register GPR = J.getOperand(0).getReg();
          MI.getOperand(0).setReg(GPR);
          lowerCmpZero(MI);
          return;
        }

        if (J.getOpcode() == MOS::STImag8 && J.getOperand(0).getReg() == Val &&
            !Defined.contains(J.getOperand(1).getReg())) {
          Register GPR = J.getOperand(1).getReg();
          MI.getOperand(0).setReg(GPR);
          lowerCmpZero(MI);
          return;
        }

        // If Val was changed, then earlier GPRs couldn't have its new value.
        if (J.modifiesRegister(Val, TRI))
          break;

        if (J.modifiesRegister(MOS::A, TRI))
          Defined.insert(MOS::A);
        if (J.modifiesRegister(MOS::X, TRI))
          Defined.insert(MOS::X);
        if (J.modifiesRegister(MOS::Y, TRI))
          Defined.insert(MOS::Y);
        if (Defined.size() == 3)
          break;
      }

      Builder.buildInstr(MOS::INC, {Val}, {Val});
      Access = Builder.buildInstr(MOS::DEC, {Val}, {Val});
    }
    Access.addDef(MOS::NZ, RegState::Implicit);
    Access->getOperand(0).setIsDead();
    break;
  }
  case MOS::A: {
    MachineInstrBuilder Access;
    if (PhysRegs.available(MRI, MOS::X))
      Access = Builder.buildInstr(MOS::TA, {MOS::X}, {Register(MOS::A)});
    else if (PhysRegs.available(MRI, MOS::Y))
      Access = Builder.buildInstr(MOS::TA, {MOS::Y}, {Register(MOS::A)});
    else {
      Access = Builder.buildInstr(MOS::CMPImm, {MOS::C},
                                  {Register(MOS::A), INT64_C(0)});
    }
    Access.addDef(MOS::NZ, RegState::Implicit);
    Access->getOperand(0).setIsDead();
    break;
  }
  case MOS::X:
  case MOS::Y: {
    MachineInstrBuilder Access;
    auto OtherReg = Val == MOS::X ? MOS::Y : MOS::X;
    if (PhysRegs.available(MRI, MOS::A))
      Access = Builder.buildInstr(MOS::T_A, {MOS::A}, {Val});
    else if (PhysRegs.available(MRI, OtherReg) && STI.hasW65816Or65EL02())
      Access = Builder.buildInstr(MOS::TX, {OtherReg}, {Val});
    else
      Access = Builder.buildInstr(MOS::CMPImm, {MOS::C}, {Val, INT64_C(0)});
    Access.addDef(MOS::NZ, RegState::Implicit);
    Access->getOperand(0).setIsDead();
    break;
  }
  }
  MI.eraseFromParent();
}

// Replaces immediate register loads with register transfers
// and increments/decrements.
// The resulting code is just as fast, but shorter.
bool MOSLateOptimization::combineLdImm(MachineBasicBlock &MBB) const {
  const auto &TII = *MBB.getParent()->getSubtarget().getInstrInfo();
  const auto *TRI = MBB.getParent()->getSubtarget().getRegisterInfo();
  const MOSSubtarget &STI = MBB.getParent()->getSubtarget<MOSSubtarget>();

  bool Changed = false;

  struct ImmLoad {
    // nullptr means exact register value is unknown.
    // Otherwise, points to the instruction that recently loaded this register.
    MachineInstr *MI = nullptr;
    // Current register value.
    int64_t Val;
  } LoadA, LoadX, LoadY;

  for (MachineInstr &MI : MBB) {
    ImmLoad *Load = nullptr;
    if (MI.getOpcode() == MOS::TA && LoadA.MI) {
      // We see a TAX or TAY and know the accumulator value.
      // TODO: handle TXA, TYA, TXY, TYX, maybe INX etc.
      switch (MI.getOperand(0).getReg()) {
      case MOS::X:
        Load = &LoadX;
        break;
      case MOS::Y:
        Load = &LoadY;
        break;
      }
      // Copy A value to X or Y.
      Load->MI = &MI;
      Load->Val = LoadA.Val;
      continue;
    }

    if (MI.getOpcode() != MOS::LDImm || !MI.getOperand(1).isImm()) {
      // If a register is overwritten with an instruction other than
      // an immediate load, mark register value as unknown.
      if (MI.modifiesRegister(MOS::A, TRI))
        LoadA.MI = nullptr;
      if (MI.modifiesRegister(MOS::X, TRI))
        LoadX.MI = nullptr;
      if (MI.modifiesRegister(MOS::Y, TRI))
        LoadY.MI = nullptr;
      continue;
    }

    // Process LD_ #.
    Register Dst = MI.getOperand(0).getReg();
    int64_t Val = MI.getOperand(1).getImm();

    // Try to replace with T__.
    switch (Dst) {
    case MOS::A: {
      Register Src;
      if (LoadX.MI && LoadX.Val == Val) {
        // LDA #imm -> TXA if X==imm
        Src = MOS::X;
        Load = &LoadX;
      }
      if (LoadY.MI && LoadY.Val == Val) {
        // LDA #imm -> TYA if Y==imm
        Src = MOS::Y;
        Load = &LoadY;
      }
      if (Load) {
        MI.setDesc(TII.get(MOS::T_A));
        MI.getOperand(1).ChangeToRegister(Src, /*isDef=*/false);
      }
      break;
    }
    case MOS::X:
    case MOS::Y:
      if (LoadA.MI && LoadA.Val == Val) {
        // LDX/LDY #imm -> TAX/TAY if A==imm
        Load = &LoadA;
        MI.setDesc(TII.get(MOS::TA));
        MI.getOperand(1).ChangeToRegister(MOS::A, /*isDef=*/false);
      } else if (STI.hasW65816Or65EL02()) {
        if (Dst == MOS::X && LoadY.MI && LoadY.Val == Val) {
          // LDX #imm -> TYX if Y==imm
          MI.setDesc(TII.get(MOS::TX));
          MI.getOperand(1).ChangeToRegister(MOS::Y, /*isDef=*/false);
        } else if (Dst == MOS::Y && LoadX.MI && LoadX.Val == Val) {
          // LDY #imm -> TXY if X==imm
          MI.setDesc(TII.get(MOS::TX));
          MI.getOperand(1).ChangeToRegister(MOS::X, /*isDef=*/false);
        }
      }
      break;
    }

    // Try to replace with IN_ or DE_.
    if (!Load) {
      switch (Dst) {
      case MOS::A:
        if (STI.hasGPRIncDec())
          if (LoadA.MI && std::abs(LoadA.Val - Val) == 1)
            Load = &LoadA; // LDA # -> INA/DEA
        break;
      case MOS::X:
        if (LoadX.MI && std::abs(LoadX.Val - Val) == 1)
          Load = &LoadX; // LDX # -> INX/DEX
        break;
      case MOS::Y:
        if (LoadY.MI && std::abs(LoadY.Val - Val) == 1)
          Load = &LoadY; // LDY # -> INY/DEY
        break;
      }

      if (Load) {
        MI.setDesc(TII.get(Val > Load->Val ? MOS::INC : MOS::DEC));
        MI.getOperand(1).ChangeToRegister(Dst, /*isDef=*/false, /*isImp=*/false,
                                          /*isKill=*/true);
        MI.tieOperands(0, 1);
      }
    }

    if (Load) {
      // Replace LD_ # with T__, IN_ or DE_.
      Changed = true;
      Load->MI->getOperand(0).setIsDead(false);
      for (MachineInstr &J : make_range(MachineBasicBlock::iterator(Load->MI),
                                        MachineBasicBlock::iterator(MI)))
        J.clearRegisterKills(Load->MI->getOperand(0).getReg(), TRI);
    }

    // Store this instruction (changed or not) and the new register value.
    switch (Dst) {
    case MOS::A:
      Load = &LoadA;
      break;
    case MOS::X:
      Load = &LoadX;
      break;
    case MOS::Y:
      Load = &LoadY;
      break;
    }

    Load->MI = &MI;
    Load->Val = Val;
  }
  return Changed;
}

// Folds branches on the carry flag after CMPImm #0. Since any unsigned byte
// value >= 0, CMPImm $reg, 0 always sets C=1. This makes:
//   - BCC (branch if C=0) dead code — never taken
//   - BCS (branch if C=1) always taken — equivalent to JMP
// This pattern arises from mechanical multi-byte unsigned comparison lowering,
// where the high-byte check against 0 is always trivially true.
bool MOSLateOptimization::foldConstantCarryBranch(
    MachineBasicBlock &MBB) const {
  const auto *TRI = MBB.getParent()->getSubtarget().getRegisterInfo();
  const auto *TII = MBB.getParent()->getSubtarget().getInstrInfo();
  bool Changed = false;

  // Find the last non-terminator instruction that modifies C.
  // If it's CMPImm #0, then C=1 at all terminators.
  MachineInstr *CmpInstr = nullptr;
  for (auto It = MBB.getFirstTerminator(); It != MBB.begin();) {
    --It;
    MachineInstr &J = *It;
    if (J.isDebugInstr())
      continue;
    if (J.modifiesRegister(MOS::C, TRI)) {
      if (J.getOpcode() == MOS::CMPImm && J.getOperand(2).isImm() &&
          J.getOperand(2).getImm() == 0)
        CmpInstr = &J;
      break;
    }
    // Non-debug instruction that doesn't modify C — keep scanning.
  }

  if (!CmpInstr)
    return false;

  // Process terminators that branch on C.
  for (MachineInstr &Term : make_early_inc_range(MBB.terminators())) {
    if (Term.getOpcode() != MOS::BR)
      continue;
    if (Term.getOperand(1).getReg() != MOS::C)
      continue;

    int64_t BrCond = Term.getOperand(2).getImm();
    MachineBasicBlock *BrTarget = Term.getOperand(0).getMBB();

    if (BrCond == 0) {
      // BCC: branch if C==0. C is always 1, so never taken — remove.
      LLVM_DEBUG(dbgs() << "Folding dead BCC after CMPImm #0: " << Term);
      MBB.removeSuccessor(BrTarget);
      Term.eraseFromParent();
      Changed = true;
    } else {
      // BCS: branch if C==1. C is always 1, so always taken.
      // Remove all terminators after this one (unreachable), then convert
      // this BR to an unconditional JMP.
      LLVM_DEBUG(dbgs() << "Folding always-taken BCS after CMPImm #0: " << Term);
      while (&MBB.back() != &Term) {
        MachineInstr &Last = MBB.back();
        if (MachineBasicBlock *Target = Last.getOperand(0).getMBB())
          MBB.removeSuccessor(Target);
        Last.eraseFromParent();
      }
      // Replace BR with JMP to the same target.
      BuildMI(MBB, Term, Term.getDebugLoc(), TII->get(MOS::JMP))
          .addMBB(BrTarget);
      Term.eraseFromParent();
      // Remove any successors that are now unreachable (e.g. fallthrough).
      for (MachineBasicBlock *Succ :
           llvm::make_early_inc_range(MBB.successors())) {
        if (Succ != BrTarget)
          MBB.removeSuccessor(Succ);
      }
      Changed = true;
      break; // No more terminators to process.
    }
  }

  if (!Changed)
    return false;

  // Check if C is still used by any remaining terminator.
  bool CStillUsed = false;
  for (MachineInstr &Term : MBB.terminators()) {
    if (Term.readsRegister(MOS::C, TRI)) {
      CStillUsed = true;
      break;
    }
  }
  if (!CStillUsed) {
    for (MachineBasicBlock *Succ : MBB.successors()) {
      if (Succ->isLiveIn(MOS::C)) {
        CStillUsed = true;
        break;
      }
    }
  }
  if (!CStillUsed)
    CmpInstr->getOperand(0).setIsDead(true);

  return true;
}

// Eliminates redundant compare instructions at the start of
// single-predecessor blocks. On 6502, conditional branches do not modify
// flags, so when a branch transfers control to a successor block, the flags
// are preserved from the compare that set them. If the successor starts with
// the same compare, it can be removed.
bool MOSLateOptimization::eliminateRedundantCompares(
    MachineFunction &MF) const {
  const auto *TRI = MF.getSubtarget().getRegisterInfo();
  bool Changed = false;

  for (MachineBasicBlock &MBB : MF) {
    // Only optimize blocks with exactly one predecessor.
    if (MBB.pred_size() != 1)
      continue;

    MachineBasicBlock *Pred = *MBB.pred_begin();

    // Find the first non-debug instruction in MBB.
    auto It = MBB.getFirstNonDebugInstr();
    if (It == MBB.end())
      continue;

    MachineInstr &CurCmp = *It;

    // Only handle CMPImm (CMP/CPX/CPY with immediate) for now.
    if (CurCmp.getOpcode() != MOS::CMPImm)
      continue;

    // CMPImm operands: 0=C(def), 1=GPR(use), 2=imm(use).
    Register CmpReg = CurCmp.getOperand(1).getReg();
    if (!CurCmp.getOperand(2).isImm())
      continue;
    int64_t CmpImm = CurCmp.getOperand(2).getImm();

    // Search backward in predecessor for a matching CMPImm.
    // Skip branches — they don't modify flags or registers on 6502.
    MachineInstr *PredCmp = nullptr;
    for (auto &J : mbb_reverse(*Pred)) {
      if (J.isBranch())
        continue;

      if (J.getOpcode() == MOS::CMPImm &&
          J.getOperand(1).getReg() == CmpReg &&
          J.getOperand(2).isImm() &&
          J.getOperand(2).getImm() == CmpImm) {
        PredCmp = &J;
        break;
      }

      // Stop if flags or the compared register are clobbered.
      if (J.modifiesRegister(MOS::NZ, TRI) ||
          J.modifiesRegister(MOS::C, TRI) ||
          J.modifiesRegister(CmpReg, TRI))
        break;
    }

    if (!PredCmp)
      continue;

    LLVM_DEBUG(dbgs() << "Eliminating redundant compare: " << CurCmp);

    // Make the predecessor's C output live if the current CMPImm's C was used.
    if (!CurCmp.getOperand(0).isDead())
      PredCmp->getOperand(0).setIsDead(false);

    // Ensure NZ is defined by the predecessor's CMPImm.
    if (!PredCmp->definesRegister(MOS::NZ, TRI) &&
        CurCmp.definesRegister(MOS::NZ, TRI))
      PredCmp->addOperand(MachineOperand::CreateReg(MOS::NZ, /*isDef=*/true,
                                                     /*isImp=*/true));

    // Remove kill flags on flag registers in predecessor's terminators
    // so the flags stay live across the branch.
    for (MachineInstr &Term : Pred->terminators()) {
      Term.clearRegisterKills(MOS::C, TRI);
      Term.clearRegisterKills(MOS::NZ, TRI);
      Term.clearRegisterKills(MOS::N, TRI);
      Term.clearRegisterKills(MOS::Z, TRI);
    }

    // Add flag registers as live-ins to this block.
    if (!MBB.isLiveIn(MOS::C))
      MBB.addLiveIn(MOS::C);
    if (!MBB.isLiveIn(MOS::NZ))
      MBB.addLiveIn(MOS::NZ);

    CurCmp.eraseFromParent();
    Changed = true;
  }

  return Changed;
}

bool MOSLateOptimization::tailJMP(MachineBasicBlock &MBB) const {
  if (MBB.size() < 2)
    return false;
  auto It = std::prev(MBB.end());
  if (It->getOpcode() != MOS::RTS)
    return false;
  MachineInstr &RTS = *It;
  --It;
  if (It->getOpcode() != MOS::JSR)
    return false;
  MachineInstr &JSR = *It;
  RTS.eraseFromParent();
  JSR.setDesc(JSR.getMF()->getSubtarget().getInstrInfo()->get(MOS::TailJMP));
  return true;
}

} // namespace

char MOSLateOptimization::ID = 0;

INITIALIZE_PASS(MOSLateOptimization, DEBUG_TYPE, "MOS Late Optimizations",
                false, false)

MachineFunctionPass *llvm::createMOSLateOptimizationPass() {
  return new MOSLateOptimization;
}
