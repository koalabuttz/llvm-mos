//===-- MOSBranchContraction.cpp - MOS Branch Contraction -----------------===//
//
// Part of LLVM-MOS, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass contracts branch-over-JMP sequences into direct conditional
// branches when the JMP target is within the ±127-byte range of a 6502
// relative branch.
//
// The NMOS 6502 lacks a BRA (branch always) instruction, so unconditional
// branches use the 3-byte JMP. When a block has a conditional branch to its
// layout successor followed by a JMP to some other target:
//
//   Bxx NextBlock    ; 2 bytes — skip JMP
//   JMP Target       ; 3 bytes — go to target
//   NextBlock:
//
// If Target is within ±127 bytes, this can be contracted to:
//
//   Bxx_inv Target   ; 2 bytes — inverted condition, direct branch
//   NextBlock:       ; falls through naturally
//
// Saving 3 bytes per contraction with no speed penalty.
//
// This pass runs after BranchRelaxation, which may create such sequences
// when relaxing out-of-range conditional branches, and also catches
// sequences produced by normal codegen via insertBranch().
//
//===----------------------------------------------------------------------===//

#include "MOSBranchContraction.h"

#include "MOS.h"
#include "MOSSubtarget.h"

#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "mos-branch-contraction"

using namespace llvm;

STATISTIC(NumContracted, "Number of branch-over-JMP sequences contracted");

namespace {

class MOSBranchContraction : public MachineFunctionPass {
public:
  static char ID;

  MOSBranchContraction() : MachineFunctionPass(ID) {
    llvm::initializeMOSBranchContractionPass(*PassRegistry::getPassRegistry());
  }

  bool runOnMachineFunction(MachineFunction &MF) override;
  StringRef getPassName() const override { return "MOS Branch Contraction"; }

private:
  const TargetInstrInfo *TII = nullptr;

  // Block offset table: offset of each block from the start of the function.
  SmallVector<unsigned, 64> BlockOffsets;
  void computeBlockInfo(MachineFunction &MF);
  bool isInBranchRange(unsigned BranchOffset, unsigned TargetOffset) const;
  bool contractBranches(MachineFunction &MF);
};

} // namespace

char MOSBranchContraction::ID = 0;

INITIALIZE_PASS(MOSBranchContraction, DEBUG_TYPE, "MOS Branch Contraction",
                false, false)

void MOSBranchContraction::computeBlockInfo(MachineFunction &MF) {
  BlockOffsets.clear();
  BlockOffsets.resize(MF.getNumBlockIDs(), 0);

  unsigned Offset = 0;
  for (const MachineBasicBlock &MBB : MF) {
    BlockOffsets[MBB.getNumber()] = Offset;
    for (const MachineInstr &MI : MBB)
      Offset += TII->getInstSizeInBytes(MI);
  }
}

bool MOSBranchContraction::isInBranchRange(unsigned BranchOffset,
                                           unsigned TargetOffset) const {
  // 6502 relative branches: offset is relative to PC after the 2-byte
  // branch instruction. Range is [-128, +127].
  int64_t Displacement = (int64_t)TargetOffset - (int64_t)(BranchOffset + 2);
  return Displacement >= -128 && Displacement <= 127;
}

bool MOSBranchContraction::contractBranches(MachineFunction &MF) {
  bool Changed = false;
  unsigned TotalCandidates = 0;
  unsigned InRangeCandidates = 0;
  unsigned NotLayoutSucc = 0;
  unsigned Contracted = 0;

  for (MachineBasicBlock &MBB : MF) {
    MachineBasicBlock *TBB = nullptr, *FBB = nullptr;
    SmallVector<MachineOperand, 4> Cond;

    if (TII->analyzeBranch(MBB, TBB, FBB, Cond))
      continue;

    // We need a conditional branch + unconditional branch.
    if (Cond.empty() || !TBB || !FBB)
      continue;

    TotalCandidates++;

    // Check if TBB is the layout successor (the conditional branch skips
    // over the JMP).
    MachineFunction::iterator NextIt = std::next(MBB.getIterator());
    if (NextIt == MF.end() || &*NextIt != TBB) {
      NotLayoutSucc++;
      continue;
    }

    // Check if FBB (the JMP target) is reachable by a direct conditional
    // branch from this block's terminator position.
    unsigned BranchOffset = BlockOffsets[MBB.getNumber()];
    // The conditional branch is at the end of the block minus the branch
    // instruction sizes. Compute exact offset of the first terminator.
    for (auto I = MBB.begin(); I != MBB.getFirstTerminator(); ++I)
      BranchOffset += TII->getInstSizeInBytes(*I);

    unsigned TargetOffset = BlockOffsets[FBB->getNumber()];

    if (!isInBranchRange(BranchOffset, TargetOffset))
      continue;

    InRangeCandidates++;

    // Contract: invert condition and branch directly to FBB.
    LLVM_DEBUG(dbgs() << "  Contracting branch-over-JMP in "
                      << printMBBReference(MBB) << ": Bxx "
                      << printMBBReference(*TBB) << " / JMP "
                      << printMBBReference(*FBB) << " -> Bxx_inv "
                      << printMBBReference(*FBB) << "\n");

    if (TII->reverseBranchCondition(Cond))
      continue; // Can't invert — skip.

    TII->removeBranch(MBB);
    TII->insertBranch(MBB, FBB, nullptr, Cond, DebugLoc());

    ++NumContracted;
    ++Contracted;
    Changed = true;
  }

  LLVM_DEBUG({
    if (TotalCandidates > 0)
      dbgs() << "MOSBranchContraction " << MF.getName() << ": "
             << TotalCandidates << " candidates, " << NotLayoutSucc
             << " not-layout-succ, " << InRangeCandidates << " in-range, "
             << Contracted << " contracted\n";
  });

  return Changed;
}

bool MOSBranchContraction::runOnMachineFunction(MachineFunction &MF) {
  TII = MF.getSubtarget().getInstrInfo();

  // Skip if the target has BRA — unconditional branches are already 2 bytes.
  const auto &STI = MF.getSubtarget<MOSSubtarget>();
  if (STI.hasBRA())
    return false;

  MF.RenumberBlocks();

  bool MadeChange = false;

  // Iterate: each contraction removes 3 bytes, which may bring other
  // JMP targets into range.
  bool Changed;
  do {
    computeBlockInfo(MF);
    Changed = contractBranches(MF);
    if (Changed) {
      MadeChange = true;
      MF.RenumberBlocks();
    }
  } while (Changed);

  return MadeChange;
}

MachineFunctionPass *llvm::createMOSBranchContractionPass() {
  return new MOSBranchContraction;
}
